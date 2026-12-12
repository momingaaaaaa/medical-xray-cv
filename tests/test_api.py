"""HTTP contract tests.

These run against the real ASGI app (via ``TestClient``) with a throwaway
checkpoint, so routing, validation, error mapping, headers and counters are all
exercised exactly as a client would see them.
"""

from __future__ import annotations

import base64
import io
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from xray.config import Settings


@contextmanager
def api_client(checkpoint: Path, **overrides: object) -> Iterator[TestClient]:
    from api.main import create_app

    settings = Settings(
        model_path=checkpoint,
        device="cpu",
        log_level="WARNING",
        **overrides,  # type: ignore[arg-type]
    )
    with TestClient(create_app(settings)) as client:
        yield client


# --------------------------------------------------------------------- ops
def test_healthz(client: TestClient) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "version" in response.json()


def test_readyz_reports_loaded_model(client: TestClient) -> None:
    response = client.get("/readyz")
    assert response.status_code == 200
    body = response.json()
    assert body["ready"] is True
    assert body["model_loaded"] is True
    assert body["device"] == "cpu"


def test_model_card(client: TestClient) -> None:
    body = client.get("/model").json()
    assert body["backbone"] == "resnet18"
    assert body["threshold"] == 0.5
    assert body["classes"] == ["NORMAL", "PNEUMONIA"]
    assert body["metrics"]["test_roc_auc"] == 0.98


def test_root_advertises_docs(client: TestClient) -> None:
    assert client.get("/").json()["docs"] == "/docs"


def test_openapi_schema_is_generated(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    for path in ("/predict", "/predict/batch", "/explain", "/healthz", "/readyz", "/model"):
        assert path in schema["paths"]


# ----------------------------------------------------------------- inference
def test_predict_returns_decision_and_headers(client: TestClient, png_bytes: bytes) -> None:
    response = client.post("/predict", files={"file": ("scan.png", png_bytes, "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] in {"NORMAL", "PNEUMONIA"}
    assert 0.0 <= body["probability"] <= 1.0
    assert body["threshold"] == 0.5
    assert body["filename"] == "scan.png"
    assert body["model_version"] == "test-1.0.0"
    assert response.headers["x-request-id"]
    assert float(response.headers["x-process-time-ms"]) >= 0


def test_predict_honours_threshold_override(client: TestClient, png_bytes: bytes) -> None:
    response = client.post(
        "/predict", files={"file": ("scan.png", png_bytes, "image/png")}, params={"threshold": 0.99}
    )
    assert response.status_code == 200
    assert response.json()["threshold"] == 0.99


def test_predict_rejects_wrong_content_type(client: TestClient) -> None:
    response = client.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 415
    error = response.json()["error"]
    assert error["code"] == "unsupported_media_type"
    assert error["request_id"] == response.headers["x-request-id"]


def test_predict_rejects_corrupt_image(client: TestClient) -> None:
    response = client.post("/predict", files={"file": ("x.png", b"not-an-image", "image/png")})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_image"


def test_predict_rejects_oversized_upload(tiny_checkpoint: Path, png_bytes: bytes) -> None:
    with api_client(tiny_checkpoint, max_upload_bytes=100) as client:
        response = client.post("/predict", files={"file": ("x.png", png_bytes, "image/png")})
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_explain_returns_decodable_pngs(client: TestClient, jpeg_bytes: bytes) -> None:
    response = client.post("/explain", files={"file": ("scan.jpg", jpeg_bytes, "image/jpeg")})
    assert response.status_code == 200
    body = response.json()

    for key in ("heatmap_png_base64", "overlay_png_base64"):
        raw = base64.b64decode(body[key])
        with Image.open(io.BytesIO(raw)) as image:
            assert image.format == "PNG"
            assert image.size == (64, 64)

    deletion = body["deletion_test"]
    assert deletion["fraction"] == pytest.approx(0.1)
    assert deletion["class_index"] in {0, 1}
    assert body["explained_class"] in {"NORMAL", "PNEUMONIA"}
    assert deletion["probability_drop"] == pytest.approx(
        deletion["base_probability"] - deletion["masked_probability"]
    )


def test_batch_scores_every_file(client: TestClient, png_bytes: bytes, jpeg_bytes: bytes) -> None:
    response = client.post(
        "/predict/batch",
        files=[
            ("files", ("a.png", png_bytes, "image/png")),
            ("files", ("b.jpg", jpeg_bytes, "image/jpeg")),
        ],
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["results"]) == 2
    assert body["errors"] == []
    assert {row["filename"] for row in body["results"]} == {"a.png", "b.jpg"}


def test_batch_reports_per_file_errors(client: TestClient, png_bytes: bytes) -> None:
    response = client.post(
        "/predict/batch",
        files=[
            ("files", ("good.png", png_bytes, "image/png")),
            ("files", ("bad.png", b"nope", "image/png")),
        ],
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["results"]) == 1
    assert body["errors"][0]["filename"] == "bad.png"
    assert body["errors"][0]["code"] == "invalid_image"


def test_batch_limit_enforced(tiny_checkpoint: Path, png_bytes: bytes) -> None:
    with api_client(tiny_checkpoint, batch_limit=1) as client:
        response = client.post(
            "/predict/batch",
            files=[
                ("files", ("a.png", png_bytes, "image/png")),
                ("files", ("b.png", png_bytes, "image/png")),
            ],
        )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "batch_limit_exceeded"


# --------------------------------------------------------------- degradation
def test_unloaded_model_is_reported_not_crashed(tmp_path: Path, png_bytes: bytes) -> None:
    with api_client(tmp_path / "missing.pth") as client:
        readiness = client.get("/readyz")
        assert readiness.status_code == 503
        assert readiness.json()["ready"] is False
        assert "not found" in readiness.json()["error"]

        prediction = client.post("/predict", files={"file": ("a.png", png_bytes, "image/png")})
        assert prediction.status_code == 503
        assert prediction.json()["error"]["code"] == "model_not_ready"

        # Liveness must stay green: the process is fine, the artefact is not.
        assert client.get("/healthz").status_code == 200


# ------------------------------------------------------------------- metrics
def test_metrics_count_traffic(client: TestClient, png_bytes: bytes) -> None:
    client.post("/predict", files={"file": ("a.png", png_bytes, "image/png")})
    client.post("/explain", files={"file": ("a.png", png_bytes, "image/png")})
    client.post("/predict", files={"file": ("bad.png", b"nope", "image/png")})

    body = client.get("/metrics").json()
    assert body["requests_total"] >= 3
    assert body["predictions_total"] >= 1
    assert body["explanations_total"] >= 1
    assert body["errors_total"] >= 1
    assert sum(body["decision_counts"].values()) >= 1
