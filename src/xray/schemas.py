"""Request and response bodies for the HTTP API.

Pydantic models here *are* the API contract: FastAPI validates requests against
them and the OpenAPI schema at ``/docs`` is generated from them.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class DeletionTestResult(BaseModel):
    """How much the predicted-class probability falls when the evidence is masked."""

    fraction: float = Field(..., ge=0, le=1, description="Share of pixels masked.")
    class_index: int = Field(..., description="Class the score was measured against.")
    base_probability: float = Field(..., ge=0, le=1)
    masked_probability: float = Field(..., ge=0, le=1)
    probability_drop: float = Field(..., ge=-1, le=1)


class PredictionResponse(BaseModel):
    filename: str
    probability: float = Field(..., ge=0, le=1, description="p(PNEUMONIA).")
    decision: str = Field(..., description="Label after applying the threshold.")
    confidence: float = Field(..., ge=0, le=1)
    threshold: float
    model_version: str
    latency_ms: float


class ExplanationResponse(PredictionResponse):
    explained_class: str = Field(..., description="Class the heat-map explains (the prediction).")
    heatmap_png_base64: str = Field(..., description="Colourised Grad-CAM, PNG, base64.")
    overlay_png_base64: str = Field(..., description="Grad-CAM blended on the radiograph.")
    deletion_test: DeletionTestResult


class BatchError(BaseModel):
    filename: str
    error: str
    code: str


class BatchPredictionResponse(BaseModel):
    results: list[PredictionResponse]
    errors: list[BatchError]


class HealthResponse(BaseModel):
    status: str
    version: str


class ReadinessResponse(BaseModel):
    ready: bool
    model_loaded: bool
    device: str | None = None
    checkpoint: str | None = None
    error: str | None = None


class ModelCard(BaseModel):
    name: str
    version: str
    backbone: str
    classes: list[str]
    img_size: int
    threshold: float
    target_layer: str
    device: str
    parameters: int
    metrics: dict[str, float]
    training_data: str
    intended_use: str


class MetricsResponse(BaseModel):
    requests_total: int
    predictions_total: int
    explanations_total: int
    errors_total: int
    decision_counts: dict[str, int]


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
