"""Checkpoint loading and the ModelBundle contract."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from xray.errors import CheckpointError
from xray.model import ModelBundle


def test_load_exposes_the_checkpoint_metadata(tiny_checkpoint: Path) -> None:
    bundle = ModelBundle.load(tiny_checkpoint, device="cpu")
    assert bundle.backbone == "resnet18"
    assert bundle.classes == ("NORMAL", "PNEUMONIA")
    assert bundle.img_size == 64
    assert bundle.threshold == 0.5
    assert bundle.version == "test-1.0.0"
    assert str(bundle.device) == "cpu"


def test_threshold_override_wins_over_checkpoint(tiny_checkpoint: Path) -> None:
    bundle = ModelBundle.load(tiny_checkpoint, device="cpu", threshold_override=0.8)
    assert bundle.threshold == 0.8


def test_img_size_override_is_applied(tiny_checkpoint: Path) -> None:
    bundle = ModelBundle.load(tiny_checkpoint, device="cpu", img_size_override=32)
    assert bundle.img_size == 32
    tensor = torch.randn(1, 3, 32, 32)
    assert bundle.predict_tensor(tensor).shape == (2,)


def test_predict_tensor_returns_a_distribution(tiny_checkpoint: Path) -> None:
    bundle = ModelBundle.load(tiny_checkpoint, device="cpu")
    probabilities = bundle.predict_tensor(torch.randn(1, 3, 64, 64))
    assert probabilities.shape == (2,)
    assert float(probabilities.sum()) == pytest.approx(1.0, abs=1e-5)
    assert np.all(probabilities >= 0.0)


def test_predict_bytes_decodes_images(tiny_checkpoint: Path, png_bytes: bytes) -> None:
    bundle = ModelBundle.load(tiny_checkpoint, device="cpu")
    probabilities, image = bundle.predict_bytes(png_bytes)
    assert probabilities.shape == (2,)
    assert image.mode == "L"


def test_decision_uses_the_threshold(tiny_checkpoint: Path) -> None:
    bundle = ModelBundle.load(tiny_checkpoint, device="cpu")
    assert bundle.decision(0.49) == "NORMAL"
    assert bundle.decision(0.51) == "PNEUMONIA"
    assert bundle.decision(0.6, threshold=0.7) == "NORMAL"


def test_explain_bytes_payload(tiny_checkpoint: Path, png_bytes: bytes) -> None:
    bundle = ModelBundle.load(tiny_checkpoint, device="cpu")
    payload = bundle.explain_bytes(png_bytes, fraction=0.2)

    assert set(payload) >= {
        "probabilities",
        "predicted_index",
        "heatmap",
        "heatmap_rgb",
        "overlay",
        "deletion_test",
        "latency_ms",
    }
    assert payload["heatmap_rgb"].shape == (64, 64, 3)
    assert payload["overlay"].shape == (64, 64, 3)
    assert payload["deletion_test"]["fraction"] == 0.2
    # The CAM explains the predicted class, not always pneumonia.
    assert payload["deletion_test"]["class_index"] == payload["predicted_index"]
    assert payload["latency_ms"] > 0


def test_card_contains_model_card_fields(tiny_checkpoint: Path) -> None:
    card = ModelBundle.load(tiny_checkpoint, device="cpu").card()
    assert card["name"] == "chest-xray-pneumonia-screening"
    assert card["parameters"] > 1_000_000
    assert card["metrics"]["test_roc_auc"] == 0.98
    assert "not a medical device" in card["intended_use"]


def test_missing_checkpoint_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ModelBundle.load(tmp_path / "absent.pth", device="cpu")


def test_malformed_checkpoint_raises_checkpoint_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.pth"
    torch.save({"not_a_state_dict": 1}, path)
    with pytest.raises(CheckpointError):
        ModelBundle.load(path, device="cpu")
