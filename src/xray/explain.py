"""Grad-CAM rendering and a quantitative *deletion test*.

Two things make an explanation trustworthy rather than decorative:

1. the heat-map is rendered from gradients of the predicted class logit with
   respect to the last convolutional feature map (Grad-CAM), and
2. it is *tested*: :func:`deletion_test` masks the highest-activation region
   and measures how far the pneumonia probability falls. A heat-map that does
   not move the prediction is a picture, not an explanation.
"""

from __future__ import annotations

import threading

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch import Tensor, nn


def apply_colormap(heat: np.ndarray) -> np.ndarray:
    """Map ``[0, 1]`` intensities to a jet-like RGB ramp, shape ``(H, W, 3)`` uint8.

    Implemented in numpy so the service does not need OpenCV just to colour a
    heat-map -- that keeps the container small and the dependency tree shallow.
    """
    x = np.clip(heat, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def _upsample(heat: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    tensor = torch.as_tensor(np.asarray(heat), dtype=torch.float32)[None, None]
    tensor = F.interpolate(tensor, size=size, mode="bilinear", align_corners=False)
    return tensor[0, 0].numpy()


def render_heatmap(heat: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinear upsample the 14x14 CAM to the input resolution and colour it."""
    heat = _upsample(heat, size)
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
    return apply_colormap(heat)


def render_overlay(
    heat: np.ndarray,
    grayscale: np.ndarray | Image.Image,
    *,
    size: tuple[int, int] | None = None,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend the coloured CAM over the radiograph.

    Returns a float RGB array in ``[0, 1]``; callers multiply by 255 to save it.
    """
    gray = np.asarray(grayscale, dtype=np.float32)
    if gray.ndim == 3:
        gray = gray[..., 0]
    if gray.max() > 1.0:
        gray = gray / 255.0
    if size is None:
        size = (gray.shape[0], gray.shape[1])
    gray = np.asarray(
        Image.fromarray((gray * 255).astype(np.uint8)).resize(size[::-1]), dtype=np.float32
    )
    gray = gray / 255.0

    colored = render_heatmap(heat, size).astype(np.float32) / 255.0
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    return np.clip(alpha * colored + (1.0 - alpha) * rgb, 0.0, 1.0)


class Explainer:
    """Thin, thread-safe wrapper around ``pytorch_grad_cam.GradCAM``.

    ``GradCAM`` installs forward/backward hooks on the target layer, so two
    concurrent calls would interleave. A lock serialises explanation only;
    plain prediction stays fully concurrent.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.cam = GradCAM(model=model, target_layers=[target_layer])
        self._lock = threading.Lock()

    def heatmap(self, x: Tensor, class_index: int = 1) -> np.ndarray:
        """Grad-CAM map for one image, shape ``(h, w)`` matching the input.

        ``pytorch-grad-cam`` upsamples the 7x7 (or 14x14) feature grid to the
        input resolution, so the array is input-sized but the *information*
        stays coarse -- which is exactly the caveat the UI states.
        """
        with self._lock, torch.enable_grad():
            cams = self.cam(
                input_tensor=x,
                targets=[ClassifierOutputTarget(class_index)],
            )
        return np.asarray(cams[0], dtype=np.float32)


@torch.no_grad()
def class_probability(model: nn.Module, x: Tensor, class_index: int) -> float:
    """Probability of one class for a single image."""
    return float(torch.softmax(model(x), dim=1)[0, class_index].item())


def deletion_test(
    model: nn.Module,
    x: Tensor,
    heatmap: np.ndarray,
    *,
    class_index: int,
    fraction: float = 0.1,
) -> dict[str, float | int]:
    """Mask the top-``fraction`` of activated pixels and re-run the model.

    The score being tracked is the probability of **the class the model
    predicted**, not always pneumonia. Masking the evidence for class 1 on an
    image the model called NORMAL measures nothing: that evidence was never
    driving the decision, and the "drop" would be an artefact of the sign.

    Filling with the image mean (rather than black) keeps the input
    in-distribution, so the drop is attributable to the removed evidence and not
    to an out-of-distribution artefact.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be in (0, 1)")

    height, width = x.shape[-2:]
    # The mask must live on the same device as the input: this service runs on
    # CUDA while the CAM array arrives as numpy on the host.
    mask = torch.as_tensor(_upsample(heatmap, (height, width)), device=x.device)
    n_mask = max(1, int(round(fraction * height * width)))
    cutoff = torch.topk(mask.flatten(), n_mask).values[-1]
    keep = (mask < cutoff).to(x.dtype)

    fill = x.mean()
    masked = x * keep + fill * (1.0 - keep)

    base = class_probability(model, x, class_index)
    after = class_probability(model, masked, class_index)
    return {
        "fraction": fraction,
        "class_index": class_index,
        "base_probability": base,
        "masked_probability": after,
        "probability_drop": base - after,
    }
