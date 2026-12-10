"""Streamlit app: Chest X-Ray pneumonia screening with Grad-CAM explainability."""

import io
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import timm
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms

# ----------------------------------------------------------------------------- config
st.set_page_config(
    page_title="Chest X-Ray Pneumonia Screening",
    page_icon="🫁",
    layout="wide",
)

PROJECT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT / "models" / "resnet50_xray.pth"
MANIFEST = PROJECT / "data" / "manifest.csv"
DATA_DIR = PROJECT / "data" / "raw"

LABELS = ["NORMAL", "PNEUMONIA"]


@st.cache_resource(show_spinner="Loading ResNet-50 checkpoint …")
def load_model():
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model = timm.create_model(ckpt.get("model_name", "resnet50"), pretrained=False, num_classes=2)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    cam = GradCAM(model=model, target_layers=[model.layer4[-1]])

    preprocess = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((ckpt.get("img_size", 224), ckpt.get("img_size", 224))),
        transforms.ToTensor(),
        transforms.Normalize(ckpt.get("mean", (0.485, 0.456, 0.406)),
                             ckpt.get("std", (0.229, 0.224, 0.225))),
    ])
    return model, cam, preprocess, device, ckpt


def analyse(pil_img, model, cam, preprocess, device):
    """Return (p_pneumonia, heatmap, overlay_rgb) for one grayscale X-ray."""
    size = preprocess.transforms[1].size[0]
    gray = pil_img.convert("L").resize((size, size))
    rgb = np.asarray(gray, dtype=np.float32) / 255.0

    x = preprocess(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = torch.softmax(model(x), dim=1)[0, 1].item()

    heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(1)])[0]
    colored = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    overlay = np.clip(0.55 * np.stack([rgb] * 3, -1) + 0.45 * colored, 0, 1)
    return prob, heat, overlay


# ----------------------------------------------------------------------------- sidebar
if not MODEL_PATH.exists():
    st.error(
        f"Checkpoint not found at `{MODEL_PATH}`.\n\n"
        "Run `notebooks/02_transfer_learning_resnet50.ipynb` first to train and export the model."
    )
    st.stop()

model, cam, preprocess, device, ckpt = load_model()
metrics = ckpt.get("metrics", {})
default_th = float(ckpt.get("threshold", 0.5))

with st.sidebar:
    st.title("🫁 Model Card")
    st.markdown(f"""
- **Backbone:** `ResNet-50` (ImageNet → fine-tuned)
- **Input:** 224 × 224, grayscale → 3-channel
- **Training:** 4,447 images, 8 epochs, BF16 AMP
- **Head:** 2-class (NORMAL / PNEUMONIA)
""")
    st.divider()

    st.subheader("Held-out test performance")
    st.metric("ROC-AUC", f"{metrics.get('test_roc_auc', float('nan')):.4f}")
    col_a, col_b = st.columns(2)
    col_a.metric("Recall", f"{metrics.get('test_recall_at_threshold', float('nan')):.2%}")
    col_b.metric("Accuracy", f"{metrics.get('test_acc_at_threshold', float('nan')):.2%}")

    st.divider()
    st.subheader("Decision threshold")
    threshold = st.slider(
        "Pneumonia probability cut-off",
        min_value=0.05, max_value=0.95, value=default_th, step=0.01,
        help="Lower → higher recall (fewer missed cases) but more false alarms. "
             "The default was chosen on the validation set to guarantee recall ≥ 95%.",
    )
    st.caption(f"Checkpoint default: **{default_th:.2f}**")

    st.divider()
    st.success(f"Inference device: **{torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}**")

# ----------------------------------------------------------------------------- header
st.title("🫁 Chest X-Ray Pneumonia Screening")
st.caption(
    "ResNet-50 with Grad-CAM: the prediction comes with a heat-map of **where the model looked** — "
    "a screening aid is only useful if a radiologist can audit it."
)

tab_single, tab_batch, tab_about = st.tabs(["Single X-Ray", "Batch", "How it works"])

# ----------------------------------------------------------------------------- single
with tab_single:
    left, right = st.columns([1, 1.6], gap="large")

    with left:
        uploaded = st.file_uploader("Upload a chest X-ray (JPG / PNG)", type=["jpg", "jpeg", "png"])
        use_sample = st.button("Use a random test image", use_container_width=True)

        pil_img, source = None, None
        if uploaded is not None:
            pil_img = Image.open(io.BytesIO(uploaded.read()))
            source = uploaded.name
        elif use_sample and MANIFEST.exists():
            df = pd.read_csv(MANIFEST)
            test = df[df.split == "test"]
            if len(test):
                row = test.sample(1, random_state=None).iloc[0]
                path = DATA_DIR / row.relpath
                if path.exists():
                    pil_img = Image.open(path)
                    source = f"{row.label} (test set)"

        if pil_img is not None:
            st.image(pil_img, caption=f"input · {source}", use_container_width=True)

    with right:
        if pil_img is not None:
            prob, heat, overlay = analyse(pil_img, model, cam, preprocess, device)
            is_pneu = prob >= threshold
            pred_label = "PNEUMONIA" if is_pneu else "NORMAL"
            confidence = prob if is_pneu else 1 - prob

            st.markdown(f"### Prediction: :{'red' if is_pneu else 'green'}[{pred_label}]")
            c1, c2, c3 = st.columns(3)
            c1.metric("p(pneumonia)", f"{prob:.3f}")
            c2.metric("Confidence", f"{confidence:.1%}")
            c3.metric("Threshold", f"{threshold:.2f}")

            if is_pneu and prob > 0.9:
                st.warning("High-confidence pneumonia pattern — refer for radiological review.")
            elif not is_pneu and prob < 0.1:
                st.success("No pneumonia pattern detected at this threshold.")

            st.markdown("#### Grad-CAM: regions driving the pneumonia score")
            c1, c2, c3 = st.columns(3)
            c1.image(Image.fromarray((np.asarray(pil_img.convert("L").resize((224, 224)))).astype("uint8")),
                     caption="input", use_container_width=True)
            c2.image(heat, caption="activation map", use_container_width=True, clamp=True)
            c3.image(overlay, caption="overlay", use_container_width=True)

            st.info(
                "The heat-map is a **coarse** 14×14 localisation — it shows which regions raise the "
                "pneumonia score, not a pixel-accurate lesion segmentation."
            )
        else:
            st.info("Upload an X-ray on the left, or click **Use a random test image**.")

# ----------------------------------------------------------------------------- batch
with tab_batch:
    st.subheader("Score multiple X-rays at once")
    files = st.file_uploader("Select one or more images", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True, key="batch")
    if files:
        rows = []
        progress = st.progress(0.0, text="Running inference …")
        for i, f in enumerate(files, 1):
            img = Image.open(io.BytesIO(f.read()))
            prob, _, _ = analyse(img, model, cam, preprocess, device)
            rows.append({
                "file": f.name,
                "p(pneumonia)": round(prob, 4),
                "decision": "PNEUMONIA" if prob >= threshold else "NORMAL",
                "confidence": f"{max(prob, 1 - prob):.1%}",
            })
            progress.progress(i / len(files), text=f"processed {i}/{len(files)}")
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Download results as CSV", df.to_csv(index=False).encode("utf-8"),
                           file_name="xray_predictions.csv", mime="text/csv")

# ----------------------------------------------------------------------------- about
with tab_about:
    st.markdown("""
### Pipeline

1. **Grayscale → 3-channel**, resized to 224×224, ImageNet normalisation.
2. **ResNet-50** fine-tuned on 4,447 images (differential LR: 1e-4 backbone / 1e-3 head).
3. **Grad-CAM** on `layer4[-1]` (14×14 grid): gradients of the pneumonia logit weight each
   feature map, giving a coarse map of evidence.
4. **Threshold** chosen on the validation set to guarantee recall ≥ 95% — in screening,
   a missed pneumonia costs far more than a false alarm.

### Why this beats a handcrafted baseline

A 32-bin intensity histogram reaches ~74% accuracy — barely above "always pneumonia" — because it
is order-agnostic: it cannot know *where* an opacity sits. The convolutional stack learns spatial
filters and the residual connections let it train deeply without vanishing gradients.

### Limitations

- Single public dataset (5,856 paediatric radiographs); not validated across sites or scanners.
- Coarse localisation only — no lesion bounding boxes.
- **Not a medical device.** Research and portfolio use only.
""")
