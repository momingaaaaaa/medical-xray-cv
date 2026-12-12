"""Reproducible evaluation CLI.

Separate from training on purpose: you can evaluate an existing checkpoint on
any split without re-running training, and the deletion test can be run on the
same images the metrics were computed from.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from xray.config import PROJECT_ROOT, Settings
from xray.data import XrayDataset, load_manifest
from xray.explain import deletion_test
from xray.metrics import binary_metrics, metrics_table, select_threshold
from xray.model import ModelBundle


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    settings = Settings()
    parser = argparse.ArgumentParser(
        description="Evaluate a trained checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, default=settings.model_path)
    parser.add_argument("--manifest", type=Path, default=settings.manifest_path)
    parser.add_argument("--data-dir", type=Path, default=settings.data_dir)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--recall-floor",
        type=float,
        default=None,
        help="Also report the highest threshold reaching this recall on the evaluated split.",
    )
    parser.add_argument("--deletion-test", type=int, default=0, help="Run on N images.")
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed for the deletion test.")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable cuDNN autotuning so repeated runs agree to the image.",
    )
    return parser.parse_args(argv)


@torch.no_grad()
def collect_scores(
    bundle: ModelBundle, dataset: XrayDataset, batch_size: int, num_workers: int
) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    labels: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    for images, targets in loader:
        logits = bundle.model(images.to(bundle.device))
        probs.append(torch.softmax(logits, dim=1)[:, 1].float().cpu().numpy())
        labels.append(targets.numpy())
    return np.concatenate(labels), np.concatenate(probs)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    bundle = ModelBundle.load(
        args.checkpoint, device=args.device, threshold_override=args.threshold
    )
    frame = load_manifest(args.manifest)
    dataset = XrayDataset(frame, args.data_dir, bundle.transform, args.split)

    labels, probs = collect_scores(bundle, dataset, args.batch_size, args.num_workers)
    metrics = binary_metrics(labels, probs, bundle.threshold)

    print(f"checkpoint : {args.checkpoint}")
    print(f"split      : {args.split} ({len(labels)} images, {labels.mean():.1%} positive)")
    print(f"threshold  : {bundle.threshold:.2f}\n")
    print(metrics_table(metrics))
    print(
        f"\nconfusion  : TP={int(metrics['tp'])} FP={int(metrics['fp'])} "
        f"TN={int(metrics['tn'])} FN={int(metrics['fn'])}"
    )

    if args.recall_floor is not None:
        floor = select_threshold(labels, probs, min_recall=args.recall_floor)
        at_floor = binary_metrics(labels, probs, floor)
        print(
            f"\nrecall >= {args.recall_floor:.0%} needs threshold {floor:.2f} "
            f"-> specificity {at_floor['specificity']:.3f}"
        )
        metrics["recall_floor"] = args.recall_floor
        metrics["threshold_at_recall_floor"] = floor
        metrics["specificity_at_recall_floor"] = at_floor["specificity"]

    if args.deletion_test:
        n = min(args.deletion_test, len(dataset))
        # Sample across the whole split: iterating from index 0 would hit one class
        # only, because the manifest is ordered NORMAL then PNEUMONIA.
        rng = np.random.default_rng(args.seed)
        indices = (
            np.arange(len(dataset))
            if n == len(dataset)
            else rng.choice(len(dataset), size=n, replace=False)
        )
        # Measure the drop on the class the model predicted, split by true label:
        # masking evidence should matter for whichever class was chosen.
        drops: dict[str, list[float]] = {name: [] for name in bundle.classes}
        for index in indices:
            image, label_id = dataset[int(index)]
            x = image.unsqueeze(0).to(bundle.device)
            with torch.no_grad():
                probabilities = torch.softmax(bundle.model(x), dim=1)[0].cpu().numpy()
            predicted = int(np.argmax(probabilities))
            heat = bundle.explainer.heatmap(x, class_index=predicted)
            stats = deletion_test(
                bundle.model, x, heat, class_index=predicted, fraction=args.fraction
            )
            drops[bundle.classes[int(label_id)]].append(float(stats["probability_drop"]))

        summary = {name: values for name, values in drops.items() if values}
        for name, values in summary.items():
            print(
                f"deletion test on {name:9s} (n={len(values):3d}, mask top {args.fraction:.0%}): "
                f"mean drop {np.mean(values):+.4f} (sd {np.std(values):.4f})"
            )
        overall = [value for values in summary.values() for value in values]
        if overall:
            print(f"deletion test overall   : mean drop {np.mean(overall):+.4f} (n={len(overall)})")
            metrics["deletion_test_mean_drop"] = float(np.mean(overall))
        for name, values in summary.items():
            metrics[f"deletion_test_drop_{name.lower()}"] = float(np.mean(values))

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"\nsaved -> {args.json_out}")
    else:
        print(f"\n(json not written; pass --json-out {PROJECT_ROOT / 'outputs' / 'eval.json'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
