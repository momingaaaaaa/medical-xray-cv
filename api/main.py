"""FastAPI application: inference, Grad-CAM explanation, health and metrics.

Design notes
------------
* The checkpoint is loaded **once** in the lifespan handler and shared across
  requests; loading a 94 MB model per request would dominate latency.
* Every inference call is dispatched with ``run_in_threadpool`` so the event
  loop keeps serving health checks while a CPU-bound forward pass runs.
* All failures are typed (:mod:`xray.errors`) and rendered by one handler, so
  clients always receive ``{"error": {"code", "message", "request_id"}}``.
"""

from __future__ import annotations

import base64
import functools
import io
import logging
import time
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
from starlette.concurrency import run_in_threadpool

from xray import __version__
from xray.config import Settings
from xray.errors import (
    BatchLimitError,
    ModelNotReadyError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
    XrayError,
)
from xray.logging import configure_logging, request_id
from xray.model import ModelBundle
from xray.schemas import (
    BatchError,
    BatchPredictionResponse,
    DeletionTestResult,
    ErrorResponse,
    ExplanationResponse,
    HealthResponse,
    MetricsResponse,
    ModelCard,
    PredictionResponse,
    ReadinessResponse,
)

log = logging.getLogger("xray.api")


def _png_base64(array: np.ndarray) -> str:
    """Encode a float RGB array in ``[0, 1]`` as a base64 PNG string."""
    buffer = io.BytesIO()
    Image.fromarray((np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory.

    Taking ``Settings`` as an argument (instead of reading the environment
    inside) is what lets the test suite point the app at a throwaway
    checkpoint without monkeypatching module globals.
    """
    settings = settings or Settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = settings
        app.state.bundle = None
        app.state.counters = Counter()
        app.state.load_error = None
        try:
            bundle = await run_in_threadpool(
                functools.partial(
                    ModelBundle.load,
                    settings.model_path,
                    device=settings.resolved_device(),
                    threshold_override=settings.threshold,
                    img_size_override=settings.img_size,
                )
            )
            app.state.bundle = bundle
            log.info(
                "model_loaded",
                extra={
                    "path": str(bundle.checkpoint_path),
                    "device": str(bundle.device),
                    "version": bundle.version,
                    "backbone": bundle.backbone,
                },
            )
        except FileNotFoundError as exc:
            app.state.load_error = str(exc)
            log.error(
                "model_missing",
                extra={
                    "path": str(settings.model_path),
                    "hint": "python scripts/download_weights.py",
                },
            )
        except Exception as exc:  # noqa: BLE001 - surface the reason at /readyz
            app.state.load_error = f"{type(exc).__name__}: {exc}"
            log.exception("model_load_failed")
        yield

    app = FastAPI(
        title="Chest X-Ray Pneumonia Screening API",
        version=__version__,
        description=(
            "ResNet-50 transfer-learning classifier with Grad-CAM explanations. "
            "Research and portfolio demonstration only — not a medical device."
        ),
        lifespan=lifespan,
        responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    )

    # ---------------------------------------------------------------- helpers
    def bundle_of(request: Request) -> ModelBundle:
        bundle = getattr(request.app.state, "bundle", None)
        if bundle is None:
            raise ModelNotReadyError("model is not loaded; see GET /readyz for the reason")
        return bundle

    def count(request: Request, key: str, amount: int = 1) -> None:
        counters = getattr(request.app.state, "counters", None)
        if isinstance(counters, Counter):
            counters[key] += amount

    async def read_upload(file: UploadFile) -> bytes:
        content_type = (file.content_type or "").split(";")[0].strip().lower()
        if content_type not in settings.allowed_content_types:
            raise UnsupportedMediaTypeError(
                f"unsupported content type {content_type!r}; "
                f"allowed: {list(settings.allowed_content_types)}"
            )
        declared = getattr(file, "size", None)
        if declared is not None and declared > settings.max_upload_bytes:
            raise PayloadTooLargeError(
                f"upload is {declared:,} bytes, limit is {settings.max_upload_bytes:,}"
            )
        data = await file.read()
        if len(data) > settings.max_upload_bytes:
            raise PayloadTooLargeError(
                f"upload is {len(data):,} bytes, limit is {settings.max_upload_bytes:,}"
            )
        return data

    def build_prediction(
        request: Request,
        bundle: ModelBundle,
        filename: str,
        probabilities: np.ndarray,
        threshold: float | None,
        latency_ms: float,
    ) -> PredictionResponse:
        cutoff = bundle.threshold if threshold is None else threshold
        probability = float(probabilities[1])
        decision = bundle.decision(probability, cutoff)
        count(request, "predictions_total")
        count(request, f"decision:{decision}")
        return PredictionResponse(
            filename=filename,
            probability=probability,
            decision=decision,
            confidence=max(probability, 1.0 - probability),
            threshold=cutoff,
            model_version=bundle.version,
            latency_ms=round(latency_ms, 2),
        )

    # -------------------------------------------------------------- middleware
    @app.middleware("http")
    async def request_context(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """Attach a correlation id, time the handler, and log one line per request."""
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        token = request_id.set(rid)
        started = time.perf_counter()
        status = 500
        response: Response | None = None
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            duration_ms = (time.perf_counter() - started) * 1000.0
            request_id.reset(token)
            count(request, "requests_total")
            log.info(
                "http_request",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status": status,
                    "duration_ms": round(duration_ms, 1),
                    "request_id": rid,
                },
            )
        response.headers["x-request-id"] = rid
        response.headers["x-process-time-ms"] = f"{(time.perf_counter() - started) * 1000.0:.1f}"
        return response

    @app.exception_handler(XrayError)
    async def handle_xray_error(request: Request, exc: XrayError) -> JSONResponse:
        count(request, "errors_total")
        level = log.warning if exc.status_code < 500 else log.error
        level(
            "request_failed",
            extra={"code": exc.code, "status": exc.status_code, "detail": exc.message},
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {**exc.to_dict(), "request_id": request_id.get()}},
        )

    # ----------------------------------------------------------------- routes
    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {
            "service": "chest-xray-pneumonia-screening",
            "docs": "/docs",
            "health": "/healthz",
            "model_card": "/model",
        }

    @app.get("/healthz", response_model=HealthResponse, tags=["ops"])
    async def healthz() -> HealthResponse:
        """Liveness: the process is up. Never touches the model."""
        return HealthResponse(status="ok", version=__version__)

    @app.get("/readyz", response_model=ReadinessResponse, tags=["ops"])
    async def readyz(request: Request, response: Response) -> ReadinessResponse:
        """Readiness: the checkpoint is loaded and predictions will succeed."""
        bundle = getattr(request.app.state, "bundle", None)
        if bundle is None:
            response.status_code = 503
            return ReadinessResponse(
                ready=False,
                model_loaded=False,
                error=getattr(request.app.state, "load_error", "not initialised"),
            )
        return ReadinessResponse(
            ready=True,
            model_loaded=True,
            device=str(bundle.device),
            checkpoint=str(bundle.checkpoint_path),
        )

    @app.get("/model", response_model=ModelCard, tags=["model"])
    async def model_card(request: Request) -> ModelCard:
        """Model card: version, threshold, held-out metrics, intended use."""
        return ModelCard(**bundle_of(request).card())

    @app.get("/metrics", response_model=MetricsResponse, tags=["ops"])
    async def metrics(request: Request) -> MetricsResponse:
        """In-process counters. Swap for Prometheus when you need time series."""
        counters: Counter[str] = request.app.state.counters
        return MetricsResponse(
            requests_total=counters["requests_total"],
            predictions_total=counters["predictions_total"],
            explanations_total=counters["explanations_total"],
            errors_total=counters["errors_total"],
            decision_counts={
                key.split(":", 1)[1]: value
                for key, value in counters.items()
                if key.startswith("decision:")
            },
        )

    @app.post("/predict", response_model=PredictionResponse, tags=["inference"])
    async def predict(
        request: Request,
        file: UploadFile = File(..., description="Chest X-ray, JPEG or PNG."),
        threshold: float | None = Query(None, gt=0.0, lt=1.0),
    ) -> PredictionResponse:
        """Pneumonia probability for a single radiograph."""
        bundle = bundle_of(request)
        data = await read_upload(file)
        started = time.perf_counter()
        probabilities, _ = await run_in_threadpool(
            functools.partial(bundle.predict_bytes, data, max_pixels=settings.max_pixels)
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        return build_prediction(
            request, bundle, file.filename or "upload", probabilities, threshold, latency_ms
        )

    @app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["inference"])
    async def predict_batch(
        request: Request,
        files: list[UploadFile] = File(..., description="Up to XRAY_BATCH_LIMIT images."),
    ) -> BatchPredictionResponse:
        """Score several radiographs in one round trip.

        Per-file failures are reported in ``errors`` instead of failing the
        whole batch — one corrupt upload should not waste the other 15.
        """
        if len(files) > settings.batch_limit:
            raise BatchLimitError(
                f"{len(files)} files submitted, batch limit is {settings.batch_limit}"
            )
        bundle = bundle_of(request)
        results: list[PredictionResponse] = []
        errors: list[BatchError] = []
        for upload in files:
            filename = upload.filename or "upload"
            try:
                data = await read_upload(upload)
                started = time.perf_counter()
                probabilities, _ = await run_in_threadpool(
                    functools.partial(bundle.predict_bytes, data, max_pixels=settings.max_pixels)
                )
                latency_ms = (time.perf_counter() - started) * 1000.0
                results.append(
                    build_prediction(request, bundle, filename, probabilities, None, latency_ms)
                )
            except XrayError as exc:
                count(request, "errors_total")
                errors.append(BatchError(filename=filename, error=exc.message, code=exc.code))
        return BatchPredictionResponse(results=results, errors=errors)

    @app.post("/explain", response_model=ExplanationResponse, tags=["inference"])
    async def explain(
        request: Request,
        file: UploadFile = File(...),
        fraction: float = Query(0.1, gt=0.0, lt=1.0, description="Deletion-test mask share."),
        threshold: float | None = Query(None, gt=0.0, lt=1.0),
    ) -> ExplanationResponse:
        """Prediction plus Grad-CAM heat-map and a deletion-test faithfulness score."""
        bundle = bundle_of(request)
        data = await read_upload(file)
        payload: dict[str, Any] = await run_in_threadpool(
            functools.partial(
                bundle.explain_bytes, data, max_pixels=settings.max_pixels, fraction=fraction
            )
        )
        count(request, "explanations_total")
        prediction = build_prediction(
            request,
            bundle,
            file.filename or "upload",
            payload["probabilities"],
            threshold,
            payload["latency_ms"],
        )
        return ExplanationResponse(
            **prediction.model_dump(),
            explained_class=bundle.classes[payload["predicted_index"]],
            heatmap_png_base64=_png_base64(payload["heatmap_rgb"]),
            overlay_png_base64=_png_base64(payload["overlay"]),
            deletion_test=DeletionTestResult(**payload["deletion_test"]),
        )

    return app


app = create_app()
