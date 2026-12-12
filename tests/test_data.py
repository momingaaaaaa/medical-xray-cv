"""Manifest loading and dataset behaviour."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import Tensor

from xray.data import XrayDataset, eval_transform, load_manifest, train_transform

SPLITS = {"train": 3, "val": 2, "test": 2}


def _make_dataset(root, splits=SPLITS, size: int = 16) -> None:
    rows = []
    rng = np.random.default_rng(0)
    for split, count in splits.items():
        for index in range(count):
            label = "PNEUMONIA" if index % 2 else "NORMAL"
            rel = f"{split}/{label}/{split}_{index}.png"
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            array = (rng.random((size, size)) * 255).astype("uint8")
            Image.fromarray(array).save(path)
            rows.append(
                {
                    "relpath": rel,
                    "split": split,
                    "label": label,
                    "label_id": int(label == "PNEUMONIA"),
                    "width": size,
                    "height": size,
                }
            )
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)


@pytest.fixture
def dataset_root(tmp_path):
    _make_dataset(tmp_path)
    return tmp_path


def test_load_manifest_reads_all_splits(dataset_root) -> None:
    frame = load_manifest(dataset_root / "manifest.csv")
    assert set(frame["split"]) == set(SPLITS)


def test_load_manifest_rejects_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="prepare_data"):
        load_manifest(tmp_path / "absent.csv")


def test_load_manifest_rejects_incomplete_split(tmp_path) -> None:
    pd.DataFrame([{"relpath": "a.png", "split": "train", "label": "NORMAL", "label_id": 0}]).to_csv(
        tmp_path / "manifest.csv", index=False
    )
    with pytest.raises(ValueError, match="missing splits"):
        load_manifest(tmp_path / "manifest.csv")


def test_dataset_len_and_item(dataset_root) -> None:
    frame = load_manifest(dataset_root / "manifest.csv")
    dataset = XrayDataset(frame, dataset_root, eval_transform(16), "train")
    assert len(dataset) == SPLITS["train"]

    tensor, label = dataset[0]
    assert isinstance(tensor, Tensor)
    assert tensor.shape == (3, 16, 16)
    assert label in {0, 1}


def test_dataset_rejects_unknown_split(dataset_root) -> None:
    frame = load_manifest(dataset_root / "manifest.csv")
    with pytest.raises(ValueError, match="no rows"):
        XrayDataset(frame, dataset_root, eval_transform(16), "nonexistent")


def test_dataset_reports_missing_image(dataset_root) -> None:
    frame = load_manifest(dataset_root / "manifest.csv")
    dataset = XrayDataset(frame, dataset_root, eval_transform(16), "train")
    (dataset_root / dataset.frame.iloc[0]["relpath"]).unlink()
    with pytest.raises(FileNotFoundError, match="image missing"):
        _ = dataset[0]


def test_train_transform_augments_eval_transform_does_not() -> None:
    rng = np.random.default_rng(7)
    array = (rng.random((40, 40)) * 255).astype("uint8")
    image = Image.fromarray(array)

    deterministic = eval_transform(16)
    assert torch.equal(deterministic(image), deterministic(image))

    stochastic = train_transform(16)
    assert not torch.equal(stochastic(image), stochastic(image))
