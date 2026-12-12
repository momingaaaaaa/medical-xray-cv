"""Image decoding and tensor preprocessing.

One single source of truth for the transform, used by training, evaluation,
the API and the UI. Divergence between the training transform and the serving
transform is the most common silent cause of an accuracy drop in production,
so it lives in exactly one place.
"""

from __future__ import annotations

import contextlib
import io

from PIL import Image, ImageOps, UnidentifiedImageError
from torch import Tensor
from torchvision import transforms

from xray.errors import InvalidImageError, PayloadTooLargeError

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def build_transform(
    img_size: int = 224,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Deterministic eval-time transform: grayscale -> 3ch -> resize -> normalise.

    Kept list-compatible so callers can inspect stages
    (``transform.transforms[1].size``).
    """
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def load_image(data: bytes, *, max_pixels: int = 40_000_000) -> Image.Image:
    """Decode raw bytes into a single-channel PIL image.

    Guards against three failures that reach a public endpoint:
    undecodable bytes, decompression bombs, and EXIF-rotated radiographs.
    """
    if not data:
        raise InvalidImageError("uploaded file is empty")

    image: Image.Image
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except UnidentifiedImageError as exc:
        raise InvalidImageError("file is not a readable image") from exc
    except (OSError, ValueError) as exc:
        raise InvalidImageError(f"truncated or corrupt image: {exc}") from exc

    if image.width * image.height > max_pixels:
        raise PayloadTooLargeError(
            f"image is {image.width}x{image.height} = {image.width * image.height:,} pixels, "
            f"limit is {max_pixels:,}"
        )

    # A broken EXIF block must never 500 the request: the pixels are still usable.
    with contextlib.suppress(Exception):
        image = ImageOps.exif_transpose(image)
    return image.convert("L")


def to_tensor(img: Image.Image, transform: transforms.Compose) -> Tensor:
    """Apply the transform and add the batch dimension: ``(3, H, W) -> (1, 3, H, W)``."""
    return transform(img).unsqueeze(0)
