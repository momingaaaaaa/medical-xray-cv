"""Reproducible training CLI.

The notebooks remain the exploration record; this script is the reproducible
path: fixed seed, deterministic split (from the manifest), metrics written as
JSON, and a checkpoint carrying its own threshold and model card so serving
never has to guess.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import subprocess
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from xray import __version__
from xray.config import PROJECT_ROOT, Settings
from xray.data import XrayDataset, eval_transform, load_manifest, train_transform
from xray.metrics import binary_metrics, metrics_table, select_threshold
from xray.preprocess import IMAGENET_MEAN, IMAGENET_STD


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    settings = Settings()
    parser = argparse.ArgumentParser(
        description="Train the chest X-ray pneumonia classifier.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--manifest", type=Path, default=settings.manifest_path)
    parser.add_argument("--data-dir", type=Path, default=settings.data_dir)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "models" / "resnet50_xray.pth")
    parser.add_argument(
        "--metrics-out", type=Path, default=PROJECT_ROOT / "outputs" / "metrics.json"
    )
    parser.add_argument("--backbone", default="resnet50")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--min-recall", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--no-pretrained", action="store_true", help="Skip ImageNet weights.")
    parser.add_argument(
        "--limit-batches", type=int, default=0, help="Debug: stop after N batches per epoch."
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable cuDNN autotuning for reproducible runs.",
    )
    return parser.parse_args(argv)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def autocast_for(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    """BF16 autocast on CUDA; a no-op on CPU (bf16 there is slower, not faster)."""
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def build_optimizer(
    model: nn.Module, lr_backbone: float, lr_head: float, weight_decay: float
) -> torch.optim.Optimizer:
    """Differential learning rates: pretrained features move slowly, the new head fast."""
    # timm creates the classifier head dynamically; mypy sees nn.Module.__getattr__'s
    # `Tensor | Module` return type at the call site, hence the ignore.
    head_module: Any = model.get_classifier()  # type: ignore[operator]
    head = list(head_module.parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    return torch.optim.AdamW(
        [
            {"params": backbone, "lr": lr_backbone},
            {"params": head, "lr": lr_head},
        ],
        weight_decay=weight_decay,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    limit_batches: int = 0,
) -> float:
    model.train()
    total_loss, seen = 0.0, 0
    for step, (images, labels) in enumerate(loader):
        if limit_batches and step >= limit_batches:
            break
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast_for(device):
            loss = F.cross_entropy(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * images.size(0)
        seen += images.size(0)
    return total_loss / max(seen, 1)


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    limit_batches: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(labels, p_pneumonia)`` for a loader."""
    model.eval()
    probs: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for step, (images, targets) in enumerate(loader):
        if limit_batches and step >= limit_batches:
            break
        logits = model(images.to(device))
        probs.append(torch.softmax(logits, dim=1)[:, 1].float().cpu().numpy())
        labels.append(targets.numpy())
    if not probs:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=float)
    return np.concatenate(labels), np.concatenate(probs)


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _loader(dataset: XrayDataset, args: argparse.Namespace, shuffle: bool) -> DataLoader[Any]:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)
    if args.deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"device={device}  backbone={args.backbone}  epochs={args.epochs}  seed={args.seed}")

    frame = load_manifest(args.manifest)
    datasets = {
        "train": XrayDataset(frame, args.data_dir, train_transform(args.img_size), "train"),
        "val": XrayDataset(frame, args.data_dir, eval_transform(args.img_size), "val"),
        "test": XrayDataset(frame, args.data_dir, eval_transform(args.img_size), "test"),
    }
    loaders = {
        "train": _loader(datasets["train"], args, shuffle=True),
        "val": _loader(datasets["val"], args, shuffle=False),
        "test": _loader(datasets["test"], args, shuffle=False),
    }
    for name, dataset in datasets.items():
        print(f"  {name:5s} {len(dataset):5d} images")

    model = timm.create_model(args.backbone, pretrained=not args.no_pretrained, num_classes=2).to(
        device
    )
    optimizer = build_optimizer(model, args.lr_backbone, args.lr_head, args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    best: dict[str, Any] = {"auc": -1.0, "epoch": -1, "state": None}
    history: list[dict[str, float]] = []
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, loaders["train"], optimizer, device, args.limit_batches)
        labels_val, probs_val = predict(model, loaders["val"], device, args.limit_batches)
        val_auc = float(roc_auc_score(labels_val, probs_val)) if labels_val.size else 0.0
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_roc_auc": val_auc})
        marker = " *" if val_auc > best["auc"] else ""
        print(
            f"epoch {epoch:2d}/{args.epochs}  loss {train_loss:.4f}  val_auc {val_auc:.4f}{marker}"
        )
        if val_auc > best["auc"]:
            best = {
                "auc": val_auc,
                "epoch": epoch,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }

    if best["state"] is None:
        raise SystemExit("training produced no checkpoint (validation AUC never improved)")

    model.load_state_dict(best["state"])
    labels_val, probs_val = predict(model, loaders["val"], device, args.limit_batches)
    threshold = select_threshold(labels_val, probs_val, min_recall=args.min_recall)

    labels_test, probs_test = predict(model, loaders["test"], device, args.limit_batches)
    test = binary_metrics(labels_test, probs_test, threshold)
    test_auc = float(roc_auc_score(labels_test, probs_test))
    val = binary_metrics(labels_val, probs_val, threshold)

    elapsed = time.perf_counter() - started
    metrics = {
        "test_roc_auc": test_auc,
        "test_acc_at_threshold": test["accuracy"],
        "test_recall_at_threshold": test["recall"],
        "test_specificity": test["specificity"],
        "test_precision": test["precision"],
        "test_f1": test["f1"],
        "test_tp": test["tp"],
        "test_fp": test["fp"],
        "test_tn": test["tn"],
        "test_fn": test["fn"],
        "val_roc_auc": val["roc_auc"],
        "val_recall_at_threshold": val["recall"],
        "threshold": threshold,
        "best_epoch": float(best["epoch"]),
        "train_seconds": round(elapsed, 1),
        "n_train": float(len(datasets["train"])),
        "n_val": float(len(datasets["val"])),
        "n_test": float(len(datasets["test"])),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_name": args.backbone,
        "state_dict": best["state"],
        "classes": ["NORMAL", "PNEUMONIA"],
        "img_size": args.img_size,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "threshold": threshold,
        "target_layer": "layer4[-1]",
        "version": __version__,
        "metrics": metrics,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "seed": args.seed,
        "history": history,
    }
    torch.save(checkpoint, args.out)
    print(f"\nsaved checkpoint -> {args.out}")

    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"saved metrics    -> {args.metrics_out}")

    print(f"\n=== held-out test @ threshold {threshold:.2f} ===")
    print(metrics_table({**test, "roc_auc": test_auc}))
    print(f"\nbest epoch {best['epoch']} (val AUC {best['auc']:.4f}); {elapsed:.0f}s total")
    return 0


def iter_loader_batches(
    loader: DataLoader[Any],
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Expose the loader as a plain iterator (useful for notebooks and tests)."""
    yield from loader


if __name__ == "__main__":
    raise SystemExit(main())
