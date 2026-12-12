"""Decoding and transform guarantees.

If the serving transform ever drifts from the training transform, accuracy
falls silently. These tests pin the observable contract instead.
"""

from __future__ import annotations

import io

import pytest
import torch
from PIL import Image

from xray.errors import InvalidImageError, PayloadTooLargeError
from xray.preprocess import build_transform, load_image, to_tensor


def test_decodes_png_to_single_channel(png_bytes: bytes) -> None:
    image = load_image(png_bytes)
    assert image.mode == "L"
    assert image.size == (64, 64)


def test_decodes_jpeg(jpeg_bytes: bytes) -> None:
    assert load_image(jpeg_bytes).mode == "L"


def test_rgb_input_is_reduced_to_one_channel() -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 24), color=(200, 10, 10)).save(buffer, format="PNG")
    image = load_image(buffer.getvalue())
    assert image.mode == "L"
    assert image.size == (32, 24)


def test_empty_payload_rejected() -> None:
    with pytest.raises(InvalidImageError, match="empty"):
        load_image(b"")


def test_non_image_bytes_rejected() -> None:
    with pytest.raises(InvalidImageError):
        load_image(b"this is definitely not an image")


def test_pixel_budget_enforced() -> None:
    buffer = io.BytesIO()
    Image.new("L", (100, 100)).save(buffer, format="PNG")
    with pytest.raises(PayloadTooLargeError):
        load_image(buffer.getvalue(), max_pixels=1_000)


def test_transform_yields_batched_normalised_tensor(png_bytes: bytes) -> None:
    transform = build_transform(32)
    tensor = to_tensor(load_image(png_bytes), transform)
    assert tensor.shape == (1, 3, 32, 32)
    assert tensor.dtype == torch.float32
    # ImageNet normalisation pushes the range well outside [0, 1].
    assert tensor.min() < 0.0 or tensor.max() > 1.0


def test_transform_is_deterministic(png_bytes: bytes) -> None:
    transform = build_transform(32)
    image = load_image(png_bytes)
    assert torch.equal(to_tensor(image, transform), to_tensor(image, transform))
