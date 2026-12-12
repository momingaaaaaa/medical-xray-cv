"""Manifest-backed dataset.

``data/manifest.csv`` (written by ``scripts/prepare_data.py``) is the single
source of truth for the splits, so training and evaluation can never disagree
about which images are held out.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import transforms

from xray.preprocess import IMAGENET_MEAN, IMAGENET_STD

SPLITS: tuple[str, ...] = ("train", "val", "test")


def load_manifest(path: str | Path) -> pd.DataFrame:
    """Read the manifest and fail loudly if a split is missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"manifest not found: {path}\nrun `python scripts/prepare_data.py` first"
        )
    frame = pd.read_csv(path)
    missing = [s for s in SPLITS if s not in set(frame["split"])]
    if missing:
        raise ValueError(f"manifest is missing splits: {missing}")
    return frame


def eval_transform(img_size: int, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> transforms.Compose:
    """Deterministic transform: grayscale -> 3ch -> resize -> normalise."""
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def train_transform(img_size: int, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> transforms.Compose:
    """Augmentation used on the training split *only*.

    Deliberately excludes horizontal flips: a chest radiograph is not
    left-right symmetric in pathology, so mirroring can change the label
    semantics (cardiac silhouette, laterality markers).
    """
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class XrayDataset(Dataset[tuple[Tensor, int]]):
    """Images listed in the manifest for one split."""

    def __init__(
        self,
        frame: pd.DataFrame,
        root: str | Path,
        transform: transforms.Compose,
        split: str = "train",
    ) -> None:
        subset = frame[frame["split"] == split].reset_index(drop=True)
        if subset.empty:
            raise ValueError(f"no rows for split {split!r}")
        self.frame = subset
        self.root = Path(root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        row = self.frame.iloc[index]
        path = self.root / row["relpath"]
        if not path.exists():
            raise FileNotFoundError(f"image missing for manifest row {index}: {path}")
        with Image.open(path) as handle:
            image = handle.convert("L")
        return self.transform(image), int(row["label_id"])
