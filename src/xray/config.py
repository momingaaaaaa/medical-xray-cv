"""Runtime configuration.

Every field can be overridden by an ``XRAY_``-prefixed environment variable or
a ``.env`` file, so the same image runs in dev and in a container without code
changes::

    XRAY_MODEL_PATH=/models/best.pth XRAY_DEVICE=cpu uvicorn api.main:app
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Settings shared by the API, the UI and the CLI entry points."""

    model_config = SettingsConfigDict(
        env_prefix="XRAY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- artefacts -------------------------------------------------------
    model_path: Path = PROJECT_ROOT / "models" / "resnet50_xray.pth"
    manifest_path: Path = PROJECT_ROOT / "data" / "manifest.csv"
    data_dir: Path = PROJECT_ROOT / "data" / "raw"

    # ---- inference -------------------------------------------------------
    device: Literal["auto", "cpu", "cuda"] = "auto"
    #: ``None`` -> use the threshold stored inside the checkpoint.
    threshold: float | None = None
    #: ``None`` -> use the image size stored inside the checkpoint.
    img_size: int | None = None

    # ---- request limits --------------------------------------------------
    max_upload_bytes: int = 8 * 1024 * 1024
    max_pixels: int = 40_000_000
    batch_limit: int = 16
    allowed_content_types: tuple[str, ...] = ("image/jpeg", "image/png")

    # ---- observability ---------------------------------------------------
    log_level: str = "INFO"
    log_json: bool = True

    def resolved_device(self) -> str:
        """Resolve ``device="auto"`` to a concrete torch device string."""
        if self.device != "auto":
            return self.device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
