"""Shared fixtures.

Tests deliberately do **not** depend on the 94 MB release checkpoint or the
1.2 GB dataset: a tiny randomly-initialised ResNet-18 is saved as a checkpoint
with the same schema, so the whole suite runs in seconds on CPU and in CI.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import timm
import torch
from fastapi.testclient import TestClient
from PIL import Image

from xray.config import Settings

IMG_SIZE = 64


@pytest.fixture(scope="session")
def tiny_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A checkpoint with the real schema but random weights and a 64px input."""
    torch.manual_seed(0)
    model = timm.create_model("resnet18", pretrained=False, num_classes=2)
    path = tmp_path_factory.mktemp("checkpoints") / "tiny.pth"
    torch.save(
        {
            "model_name": "resnet18",
            "state_dict": model.state_dict(),
            "classes": ["NORMAL", "PNEUMONIA"],
            "img_size": IMG_SIZE,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "threshold": 0.5,
            "target_layer": "layer4[-1]",
            "version": "test-1.0.0",
            "metrics": {"test_roc_auc": 0.98, "test_acc_at_threshold": 0.92},
        },
        path,
    )
    return path


@pytest.fixture
def settings(tiny_checkpoint: Path) -> Settings:
    return Settings(
        model_path=tiny_checkpoint,
        device="cpu",
        log_level="WARNING",
        log_json=True,
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    from api.main import create_app

    with TestClient(create_app(settings)) as test_client:
        yield test_client


def _png(size: int = IMG_SIZE, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    array = (rng.random((size, size)) * 255).astype("uint8")
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def png_bytes() -> bytes:
    return _png()


@pytest.fixture
def jpeg_bytes() -> bytes:
    rng = np.random.default_rng(1)
    array = (rng.random((IMG_SIZE, IMG_SIZE)) * 255).astype("uint8")
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture
def tiny_model() -> torch.nn.Module:
    torch.manual_seed(0)
    model = timm.create_model("resnet18", pretrained=False, num_classes=2)
    model.eval()
    return model
