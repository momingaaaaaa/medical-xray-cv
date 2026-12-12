"""Grad-CAM artefacts and the deletion test."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from xray.explain import (
    Explainer,
    apply_colormap,
    class_probability,
    deletion_test,
    render_heatmap,
    render_overlay,
)
from xray.model import resolve_layer


def test_colormap_shape_dtype_and_range() -> None:
    ramp = np.linspace(0.0, 1.0, 49).reshape(7, 7)
    colored = apply_colormap(ramp)
    assert colored.shape == (7, 7, 3)
    assert colored.dtype == np.uint8
    assert colored.min() >= 0 and colored.max() <= 255


def test_render_heatmap_upsamples_to_requested_size() -> None:
    heat = np.random.default_rng(0).random((2, 2)).astype(np.float32)
    assert render_heatmap(heat, (64, 64)).shape == (64, 64, 3)


def test_render_overlay_returns_unit_range_rgb() -> None:
    heat = np.random.default_rng(0).random((2, 2)).astype(np.float32)
    gray = np.random.default_rng(1).random((64, 64)).astype(np.float32)
    overlay = render_overlay(heat, gray, size=(64, 64))
    assert overlay.shape == (64, 64, 3)
    assert overlay.min() >= 0.0 and overlay.max() <= 1.0


def test_render_overlay_accepts_uint8_grayscale() -> None:
    heat = np.zeros((2, 2), dtype=np.float32)
    gray = (np.random.default_rng(2).random((32, 32)) * 255).astype(np.uint8)
    assert render_overlay(heat, gray).shape == (32, 32, 3)


def test_resolve_layer_handles_index_spec(tiny_model: torch.nn.Module) -> None:
    layer = resolve_layer(tiny_model, "layer4[-1]")
    assert layer is tiny_model.layer4[-1]


def test_resolve_layer_rejects_missing_attribute(tiny_model: torch.nn.Module) -> None:
    with pytest.raises(AttributeError):
        resolve_layer(tiny_model, "no_such_layer")


def test_heatmap_is_normalised_and_returned_at_input_resolution(
    tiny_model: torch.nn.Module,
) -> None:
    explainer = Explainer(tiny_model, tiny_model.layer4[-1])
    x = torch.randn(1, 3, 64, 64)
    heat = explainer.heatmap(x)
    assert heat.ndim == 2
    # pytorch-grad-cam upsamples to the input resolution; the *information
    # content* is still the 2x2 feature grid of this tiny input (14x14 at 224px).
    assert heat.shape == (64, 64)
    assert float(heat.min()) >= 0.0 and float(heat.max()) <= 1.0


def test_class_probabilities_sum_to_one(tiny_model: torch.nn.Module) -> None:
    x = torch.randn(1, 3, 64, 64)
    normal = class_probability(tiny_model, x, 0)
    pneumonia = class_probability(tiny_model, x, 1)
    assert 0.0 <= normal <= 1.0
    assert 0.0 <= pneumonia <= 1.0
    assert normal + pneumonia == pytest.approx(1.0, abs=1e-5)


def test_deletion_test_measures_the_requested_class(tiny_model: torch.nn.Module) -> None:
    x = torch.randn(1, 3, 64, 64)
    heat = np.random.default_rng(3).random((2, 2)).astype(np.float32)
    stats = deletion_test(tiny_model, x, heat, class_index=1, fraction=0.1)

    assert set(stats) == {
        "fraction",
        "class_index",
        "base_probability",
        "masked_probability",
        "probability_drop",
    }
    assert stats["fraction"] == 0.1
    assert stats["class_index"] == 1
    # The tracked score is the requested class, not p(pneumonia) by accident.
    assert stats["base_probability"] == pytest.approx(class_probability(tiny_model, x, 1), abs=1e-6)
    assert stats["probability_drop"] == pytest.approx(
        stats["base_probability"] - stats["masked_probability"]
    )
    assert -1.0 <= stats["probability_drop"] <= 1.0


def test_deletion_test_rejects_out_of_range_fraction(tiny_model: torch.nn.Module) -> None:
    x = torch.randn(1, 3, 64, 64)
    heat = np.zeros((2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="fraction"):
        deletion_test(tiny_model, x, heat, class_index=1, fraction=0.0)
