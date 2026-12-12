"""Typed exceptions.

Carrying the HTTP status code on the exception keeps the API layer free of
``if error == ...`` branching: one handler renders every error consistently.
"""

from __future__ import annotations


class XrayError(Exception):
    """Base class for all expected (non-bug) failures."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


class InvalidImageError(XrayError):
    """The uploaded bytes are not a decodable image."""

    status_code = 422
    code = "invalid_image"


class UnsupportedMediaTypeError(XrayError):
    """The upload declares a content type outside the allow-list."""

    status_code = 415
    code = "unsupported_media_type"


class PayloadTooLargeError(XrayError):
    """Upload size or decoded pixel count exceeds the configured limit."""

    status_code = 413
    code = "payload_too_large"


class BatchLimitError(XrayError):
    """More files than the server is willing to process in one call."""

    status_code = 413
    code = "batch_limit_exceeded"


class ModelNotReadyError(XrayError):
    """The checkpoint is not loaded, so predictions are impossible."""

    status_code = 503
    code = "model_not_ready"


class CheckpointError(XrayError):
    """The checkpoint is present but malformed or incompatible."""

    status_code = 500
    code = "checkpoint_invalid"
