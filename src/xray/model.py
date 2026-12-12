"""Checkpoint loading and the single inference entry point.

Everything the service needs to answer a request lives in one :class:`ModelBundle`
built once at startup: weights, transform, decision threshold, model card.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
from PIL import Image
from torch import Tensor, nn
from torchvision import transforms

from xray.errors import CheckpointError
from xray.explain import Explainer, deletion_test, render_heatmap, render_overlay
from xray.preprocess import IMAGENET_MEAN, IMAGENET_STD, build_transform, load_image, to_tensor

DEFAULT_CLASSES: tuple[str, ...] = ("NORMAL", "PNEUMONIA")
DEFAULT_TARGET_LAYER = "layer4[-1]"


def resolve_layer(model: nn.Module, spec: str) -> nn.Module:
    """Resolve a layer from a dotted spec such as ``layer4[-1]`` or ``conv_head``."""
    current: Any = model
    for part in spec.split("."):
        if part.endswith("]") and "[" in part:
            name, index = part[:-1].split("[", 1)
            current = getattr(current, name)[int(index)]
        else:
            current = getattr(current, part)
    if not isinstance(current, nn.Module):
        raise CheckpointError(f"target layer {spec!r} is not an nn.Module")
    return current


@dataclass
class ModelBundle:
    """A loaded model plus everything needed to explain and document it."""

    model: nn.Module
    explainer: Explainer
    transform: transforms.Compose
    classes: tuple[str, ...]
    img_size: int
    threshold: float
    device: torch.device
    backbone: str
    version: str
    metrics: dict[str, float] = field(default_factory=dict)
    checkpoint_path: Path | None = None
    target_layer: str = DEFAULT_TARGET_LAYER

    # ------------------------------------------------------------------ load
    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        device: str = "auto",
        threshold_override: float | None = None,
        img_size_override: int | None = None,
    ) -> ModelBundle:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"checkpoint not found: {path}")

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise CheckpointError("checkpoint must be a dict containing 'state_dict'")

        classes = tuple(ckpt.get("classes", DEFAULT_CLASSES))
        backbone = str(ckpt.get("model_name", "resnet50"))
        img_size = int(img_size_override or ckpt.get("img_size", 224))
        mean = tuple(ckpt.get("mean", IMAGENET_MEAN))
        std = tuple(ckpt.get("std", IMAGENET_STD))
        threshold = round(
            float(
                threshold_override if threshold_override is not None else ckpt.get("threshold", 0.5)
            ),
            6,
        )
        # Keep the model card numeric: checkpoints may carry provenance strings
        # (e.g. "measured_with") that would fail ModelCard.metrics validation.
        metrics = {
            key: float(value)
            for key, value in ckpt.get("metrics", {}).items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        target_layer = str(ckpt.get("target_layer", DEFAULT_TARGET_LAYER))

        model = timm.create_model(backbone, pretrained=False, num_classes=len(classes))
        model.load_state_dict(ckpt["state_dict"])

        torch_device = torch.device(device if device != "auto" else _auto_device())
        model.to(torch_device)
        model.eval()

        return cls(
            model=model,
            explainer=Explainer(model, resolve_layer(model, target_layer)),
            transform=build_transform(img_size, mean, std),
            classes=classes,
            img_size=img_size,
            threshold=threshold,
            device=torch_device,
            backbone=backbone,
            version=str(ckpt.get("version", "1.0.0")),
            metrics=metrics,
            checkpoint_path=path,
            target_layer=target_layer,
        )

    # --------------------------------------------------------------- predict
    @torch.no_grad()
    def predict_tensor(self, x: Tensor) -> np.ndarray:
        """Class probabilities for a ``(1, 3, H, W)`` batch, as ``np.ndarray``."""
        logits = self.model(x.to(self.device))
        return torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

    def predict_image(self, img: Image.Image) -> np.ndarray:
        return self.predict_tensor(to_tensor(img, self.transform))

    def predict_bytes(
        self, data: bytes, *, max_pixels: int = 40_000_000
    ) -> tuple[np.ndarray, Image.Image]:
        """Decode, preprocess, predict. Returns ``(probabilities, image)``."""
        img = load_image(data, max_pixels=max_pixels)
        return self.predict_image(img), img

    # ----------------------------------------------------------------- explain
    def explain_bytes(
        self,
        data: bytes,
        *,
        max_pixels: int = 40_000_000,
        fraction: float = 0.1,
    ) -> dict[str, Any]:
        """Predict one image and return the Grad-CAM artefacts and deletion test.

        The CAM and the deletion test both target the **predicted** class: for a
        NORMAL prediction, explaining the pneumonia logit would be explaining a
        decision the model did not make.
        """
        started = time.perf_counter()
        probs, img = self.predict_bytes(data, max_pixels=max_pixels)
        predicted = int(np.argmax(probs))
        x = to_tensor(img, self.transform).to(self.device)

        heat = self.explainer.heatmap(x, class_index=predicted)
        size = (self.img_size, self.img_size)
        gray = np.asarray(img.resize(size), dtype=np.float32) / 255.0

        stats = deletion_test(self.model, x, heat, class_index=predicted, fraction=fraction)
        return {
            "probabilities": probs,
            "predicted_index": predicted,
            "heatmap": heat,
            "heatmap_rgb": render_heatmap(heat, size),
            "overlay": render_overlay(heat, gray, size=size),
            "deletion_test": stats,
            "latency_ms": (time.perf_counter() - started) * 1000.0,
        }

    # ------------------------------------------------------------------- card
    def decision(self, probability: float, threshold: float | None = None) -> str:
        cutoff = self.threshold if threshold is None else threshold
        return self.classes[1] if probability >= cutoff else self.classes[0]

    def card(self) -> dict[str, Any]:
        """Model card served at ``GET /model``."""
        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "name": "chest-xray-pneumonia-screening",
            "version": self.version,
            "backbone": self.backbone,
            "classes": list(self.classes),
            "img_size": self.img_size,
            "threshold": self.threshold,
            "target_layer": self.target_layer,
            "device": str(self.device),
            "parameters": n_params,
            "metrics": self.metrics,
            "training_data": "Chest X-Ray Images (Pneumonia), 5,856 paediatric radiographs",
            "intended_use": "Research and portfolio demonstration; not a medical device.",
        }


def _auto_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"
