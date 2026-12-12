"""End-to-end smoke tests for the training and evaluation CLIs.

One epoch, two batches, random weights: fast enough for CI, and it still
proves the whole artefact contract -- checkpoint schema, threshold selection,
metrics JSON, and that ``evaluate`` can consume what ``train`` produced.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from xray import evaluate, train

SPLIT_SIZES = {"train": 8, "val": 4, "test": 4}


@pytest.fixture(scope="module")
def synthetic_dataset(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("dataset")
    rng = np.random.default_rng(0)
    rows = []
    for split, count in SPLIT_SIZES.items():
        for index in range(count):
            label = "PNEUMONIA" if index % 2 else "NORMAL"
            rel = f"{split}/{label}/{split}_{index}.png"
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            array = (rng.random((32, 32)) * 255).astype("uint8")
            Image.fromarray(array).save(path)
            rows.append(
                {
                    "relpath": rel,
                    "split": split,
                    "label": label,
                    "label_id": int(label == "PNEUMONIA"),
                    "width": 32,
                    "height": 32,
                }
            )
    manifest = root / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return root, manifest


@pytest.fixture(scope="module")
def trained_checkpoint(
    synthetic_dataset: tuple[Path, Path], tmp_path_factory: pytest.TempPathFactory
) -> Path:
    root, manifest = synthetic_dataset
    out = tmp_path_factory.mktemp("models") / "smoke.pth"
    code = train.main(
        [
            "--manifest", str(manifest),
            "--data-dir", str(root),
            "--out", str(out),
            "--metrics-out", str(out.with_suffix(".json")),
            "--backbone", "resnet18",
            "--img-size", "32",
            "--epochs", "1",
            "--batch-size", "2",
            "--num-workers", "0",
            "--device", "cpu",
            "--no-pretrained",
            "--limit-batches", "1",
            "--seed", "0",
        ]
    )  # fmt: skip
    assert code == 0
    return out


def test_training_writes_a_complete_checkpoint(trained_checkpoint: Path) -> None:
    assert trained_checkpoint.exists()
    checkpoint = torch.load(trained_checkpoint, weights_only=False)

    for key in (
        "state_dict",
        "model_name",
        "classes",
        "img_size",
        "threshold",
        "metrics",
        "target_layer",
        "version",
        "trained_at",
        "git_sha",
    ):
        assert key in checkpoint
    assert checkpoint["model_name"] == "resnet18"
    assert checkpoint["img_size"] == 32
    assert 0.0 <= checkpoint["threshold"] <= 1.0
    assert "test_roc_auc" in checkpoint["metrics"]
    assert checkpoint["history"][0]["epoch"] == 1


def test_training_writes_metrics_json(trained_checkpoint: Path) -> None:
    metrics = json.loads(trained_checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
    assert metrics["n_train"] == SPLIT_SIZES["train"]
    assert metrics["n_test"] == SPLIT_SIZES["test"]
    assert metrics["train_seconds"] >= 0


def test_evaluate_consumes_the_checkpoint(
    trained_checkpoint: Path,
    synthetic_dataset: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    root, manifest = synthetic_dataset
    json_out = tmp_path / "eval.json"
    code = evaluate.main(
        [
            "--checkpoint", str(trained_checkpoint),
            "--manifest", str(manifest),
            "--data-dir", str(root),
            "--split", "test",
            "--num-workers", "0",
            "--device", "cpu",
            "--deletion-test", "2",
            "--json-out", str(json_out),
        ]
    )  # fmt: skip
    assert code == 0

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["n"] == SPLIT_SIZES["test"]
    assert "accuracy" in payload and "recall" in payload
    assert "deletion_test_mean_drop" in payload


def test_evaluate_reports_threshold_for_recall_floor(
    trained_checkpoint: Path,
    synthetic_dataset: tuple[Path, Path],
) -> None:
    root, manifest = synthetic_dataset
    code = evaluate.main(
        [
            "--checkpoint", str(trained_checkpoint),
            "--manifest", str(manifest),
            "--data-dir", str(root),
            "--split", "val",
            "--num-workers", "0",
            "--device", "cpu",
            "--recall-floor", "0.9",
        ]
    )  # fmt: skip
    assert code == 0
