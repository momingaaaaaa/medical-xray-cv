"""Streamlit UI — a thin client over the FastAPI service.

Deliberately imports **no torch**: the UI cannot diverge from serving-time
preprocessing because it never touches the model, only HTTP. That is also why
the deployed image can stay small and the frontend can be restarted without
reloading 94 MB of weights.
"""

from __future__ import annotations

import base64
import contextlib
import io
import mimetypes
import os

import httpx
import pandas as pd
import streamlit as st
from PIL import Image

API_URL = os.getenv("XRAY_API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = float(os.getenv("XRAY_API_TIMEOUT", "120"))

st.set_page_config(page_title="Chest X-Ray Pneumonia Screening", page_icon="🫁", layout="wide")


# --------------------------------------------------------------------- helpers
def _client() -> httpx.Client:
    return httpx.Client(base_url=API_URL, timeout=TIMEOUT)


def get_json(path: str) -> dict:
    with _client() as client:
        response = client.get(path)
        response.raise_for_status()
        return response.json()


def post_files(path: str, files: list[tuple[str, bytes]], **params) -> dict:
    payload = [
        ("file", (name, data, mimetypes.guess_type(name)[0] or "application/octet-stream"))
        for name, data in files
    ]
    with _client() as client:
        if len(payload) == 1:
            response = client.post(path, files={"file": payload[0][1]}, params=params)
        else:
            response = client.post(f"{path}/batch", files=payload, params=params)
        if response.status_code >= 400:
            detail = response.text
            with contextlib.suppress(Exception):
                detail = response.json()["error"]["message"]
            raise httpx.HTTPStatusError(detail, request=response.request, response=response)
        return response.json()


def decode_png(encoded: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(encoded)))


def api_alive() -> bool:
    try:
        return get_json("/healthz").get("status") == "ok"
    except Exception:  # noqa: BLE001
        return False


# ------------------------------------------------------------------ connectivity
if not api_alive():
    st.error(
        f"Cannot reach the inference API at `{API_URL}`.\n\n"
        "Start it first:\n\n```bash\nuvicorn api.main:app --port 8000\n```"
    )
    st.stop()

readiness = get_json("/readyz")
card = get_json("/model")

# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🫁 Model Card")
    st.markdown(
        f"""
- **Backbone:** `{card["backbone"]}` (ImageNet → fine-tuned)
- **Input:** {card["img_size"]} × {card["img_size"]}, grayscale → 3-channel
- **Parameters:** {card["parameters"] / 1e6:.1f} M
- **Version:** `{card["version"]}`
- **Device:** `{card["device"]}`
"""
    )
    st.divider()
    st.subheader("Held-out test performance")
    metrics = card.get("metrics", {})
    col_a, col_b = st.columns(2)
    col_a.metric("ROC-AUC", f"{metrics.get('test_roc_auc', float('nan')):.4f}")
    col_b.metric("Accuracy", f"{metrics.get('test_acc_at_threshold', float('nan')):.2%}")
    col_a.metric("Recall", f"{metrics.get('test_recall_at_threshold', float('nan')):.2%}")
    col_b.metric("Specificity", f"{metrics.get('test_specificity', float('nan')):.2%}")

    st.divider()
    st.subheader("Decision threshold")
    threshold = st.slider(
        "Pneumonia probability cut-off",
        min_value=0.05,
        max_value=0.95,
        value=float(card["threshold"]),
        step=0.01,
        help="Lower → higher recall (fewer missed cases) but more false alarms. The default was "
        "chosen on the validation set to guarantee recall ≥ 95%.",
    )

# --------------------------------------------------------------------- header
st.title("🫁 Chest X-Ray Pneumonia Screening")
st.caption(
    "ResNet-50 with Grad-CAM: every prediction comes with a heat-map of "
    "**where the model looked**, plus a deletion test that measures whether masking that "
    "region actually changes the answer. Screening aid only — not a medical device."
)

tab_single, tab_batch, tab_about = st.tabs(["Single X-Ray", "Batch", "How it works"])

# --------------------------------------------------------------------- single
with tab_single:
    left, right = st.columns([1, 1.6], gap="large")
    with left:
        uploaded = st.file_uploader("Upload a chest X-ray (JPG / PNG)", type=["jpg", "jpeg", "png"])

    if uploaded is None:
        with right:
            st.info("Upload a radiograph to get a prediction and its Grad-CAM explanation.")
    else:
        data = uploaded.getvalue()
        with st.spinner("Running inference and Grad-CAM …"):
            result = post_files(
                "/explain", [(uploaded.name, data)], threshold=threshold, fraction=0.1
            )
        with left:
            st.image(
                Image.open(io.BytesIO(data)),
                caption=f"input · {uploaded.name}",
                use_container_width=True,
            )
        with right:
            is_pneumonia = result["decision"] == "PNEUMONIA"
            st.markdown(
                f"### Prediction: :{'red' if is_pneumonia else 'green'}[{result['decision']}]"
            )
            c1, c2, c3 = st.columns(3)
            c1.metric("p(pneumonia)", f"{result['probability']:.3f}")
            c2.metric("Confidence", f"{result['confidence']:.1%}")
            c3.metric("Latency", f"{result['latency_ms']:.0f} ms")

            st.markdown(f"#### Grad-CAM: regions driving the {result['explained_class']} decision")
            c1, c2 = st.columns(2)
            c1.image(
                decode_png(result["overlay_png_base64"]),
                caption="overlay",
                use_container_width=True,
            )
            c2.image(
                decode_png(result["heatmap_png_base64"]),
                caption="activation map",
                use_container_width=True,
            )

            test = result["deletion_test"]
            st.metric(
                "Deletion test: drop in p(predicted class) when the top 10% of "
                "activated pixels is masked",
                f"{test['probability_drop']:+.3f}",
                help=f"p before = {test['base_probability']:.3f}, "
                f"p after masking = {test['masked_probability']:.3f}. "
                "A large positive drop means the heat-map really is the evidence.",
            )
            st.info(
                "The heat-map is a **coarse** 14×14 localisation: it shows which regions raise the "
                "score of the predicted class, not a pixel-accurate lesion segmentation."
            )

# ---------------------------------------------------------------------- batch
with tab_batch:
    st.subheader("Score multiple X-rays at once")
    uploads = st.file_uploader(
        "Select one or more images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch",
    )
    if uploads:
        with st.spinner(f"Scoring {len(uploads)} image(s) …"):
            payload = post_files("/predict", [(u.name, u.getvalue()) for u in uploads])
        if payload["results"]:
            frame = pd.DataFrame(
                [
                    {
                        "file": row["filename"],
                        "p(pneumonia)": round(row["probability"], 4),
                        "decision": row["decision"],
                        "confidence": f"{row['confidence']:.1%}",
                    }
                    for row in payload["results"]
                ]
            )
            st.dataframe(frame, use_container_width=True, hide_index=True)
            st.download_button(
                "Download results as CSV",
                frame.to_csv(index=False).encode("utf-8"),
                file_name="xray_predictions.csv",
                mime="text/csv",
            )
        for error in payload["errors"]:
            st.warning(f"`{error['filename']}` — {error['error']} ({error['code']})")

# ---------------------------------------------------------------------- about
with tab_about:
    st.markdown(
        f"""
### Pipeline

1. **Grayscale → 3-channel**, resized to {card["img_size"]}×{card["img_size"]}, ImageNet
   normalisation — the exact same transform class is used in training and in serving
   (`xray.preprocess`).
2. **ResNet-50** fine-tuned on 4,447 images (differential LR: 1e-4 backbone / 1e-3 head).
3. **Grad-CAM** on `{card["target_layer"]}` (14×14 grid): gradients of the **predicted class**
   logit weight each feature map, giving a coarse map of evidence.
4. **Deletion test**: the top 10% of activated pixels are replaced with the image mean and the
   model is re-run. The measured probability drop separates a real explanation from a
   pretty picture.

### Why this architecture

A 32-bin intensity histogram reaches ~74% accuracy — barely above "always pneumonia" — because it
is order-agnostic: it cannot know *where* an opacity sits. The convolutional stack learns spatial
filters, and residual connections let 50 layers train without vanishing gradients.

### Limitations

- Single public dataset (5,856 paediatric radiographs); not validated across sites or scanners.
- Coarse localisation only — no lesion bounding boxes.
- **Not a medical device.** Research and portfolio use only.
"""
    )
