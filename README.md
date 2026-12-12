# 🫁 Chest X-Ray Pneumonia Detection — ResNet-50 + Grad-CAM, served as an API

**English** | [简体中文](README_zh.md)

![ci](https://github.com/momingaaaaaa/medical-xray-cv/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11-blue)
![license](https://img.shields.io/badge/license-MIT-green)

An end-to-end computer-vision system that flags pneumonia on chest radiographs — and shows a
radiologist **where it looked**. A ResNet-50 fine-tuned with transfer learning is benchmarked
against a handcrafted-feature baseline, made auditable with Grad-CAM heat-maps and a deletion
test, packaged as an installable Python package, and served through FastAPI with a thin
Streamlit frontend.

This repository is deliberately *not* only a notebook: preprocessing exists once, the model loads
once per process, errors map to HTTP codes, and a test suite runs on CI without a GPU, a dataset,
or the 94 MB checkpoint.

| | |
| :--- | :--- |
| **Tests** | 62 tests, 96% branch coverage, no GPU / no dataset required |
| **Quality gates** | `ruff` + `mypy` clean, enforced in CI |
| **Serving** | FastAPI (`/predict`, `/predict/batch`, `/explain`, `/healthz`, `/readyz`, `/model`, `/metrics`) |
| **Packaging** | `pyproject.toml`, Dockerfile (API + UI stages), docker-compose |
| **Held-out test** | 92.1% accuracy, 0.979 ROC-AUC, 98.0% sensitivity at 82.5% specificity |

---

## 🎯 Problem Statement

Pneumonia screening from a chest X-ray is a decision problem where the two error types are **not**
equally costly:

- A **missed pneumonia (false negative)** delays antibiotics and can be fatal.
- A **false alarm (false positive)** triggers extra imaging, cost, and anxiety — but is recoverable.

So the model is tuned to hold **recall above 95%**, and the specificity given up to reach it is
reported honestly. Accuracy alone is meaningless here: with pneumonia at 62.5% of the test set,
"always pneumonia" already scores 62.5%.

There is a second, harder requirement: a clinician will not act on a black box. Every prediction
must come with a **localisation of evidence** — and that localisation must be testable, which is
what the deletion test below is for.

---

## 📊 Dataset

**Chest X-Ray Images (Pneumonia)** — 5,856 paediatric chest radiographs, two classes: `NORMAL`
and `PNEUMONIA`.

| Split | NORMAL | PNEUMONIA | Total | Pneumonia % |
| :--- | :---: | :---: | :---: | :---: |
| Train | 1,147 | 3,300 | 4,447 | 74.2% |
| Validation | 202 | 583 | 785 | 74.3% |
| Test (holdout) | 234 | 390 | 624 | 62.5% |
| **Total** | **1,583** | **4,273** | **5,856** | **73.0%** |

**Two deliberate decisions about the split:**

1. The official Kaggle split ships a **16-image validation set** — statistically useless. We keep
   the official test set untouched (for comparability with published work) and re-split
   train+val 85/15 **with stratification**, giving a usable 785-image validation set.
2. Note the **prior shift**: train is 74.2% pneumonia but test is 62.5%. Test accuracy is
   therefore not comparable to train accuracy, and all results below are reported per class.

Raw images vary from **384×127 to 2916×2713** pixels, so resizing and normalisation are mandatory
rather than cosmetic.

---

## 🧠 Approach

| Stage | Design |
| :--- | :--- |
| Backbone | `resnet50` (ImageNet-1k pretrained, via `timm`), 23.5 M trainable params |
| Input | Grayscale → 3-channel, 224×224, ImageNet mean/std |
| Train augmentation | RandomResizedCrop(0.85–1.0), rotation ±10°, brightness/contrast jitter ±15% |
| Eval transform | Resize + normalise **only** |
| Loss | Cross-entropy |
| Optimiser | AdamW, differential LR: **1e-4** backbone / **1e-3** head, weight decay 1e-4 |
| Schedule | Cosine annealing, 8 epochs, batch 32 |
| Precision | **BF16 mixed precision** (RTX 5070 Laptop, CUDA 12.8) |
| Checkpoint selection | Best **validation ROC-AUC** (threshold-free) |
| Decision threshold | Highest threshold on validation still reaching **recall ≥ 95%** |

**Why ResNet-50?** A plain very-deep CNN suffers from vanishing gradients: repeated Jacobian
multiplication drives the backprop signal toward zero. A residual block computes `H(x) = F(x) + x`,
and that identity term contributes a `+1` to the gradient — a lossless "gradient highway" that lets
50+ layers train stably.

**Augmentation discipline (the classic interview trap).** Augmentation is applied to the **training
set only**; validation and test receive deterministic resize + normalisation. Applying augmentation
to the eval sets leaks information and inflates metrics.

**Why no horizontal flip?** A chest radiograph is *not* left-right symmetric in pathology. Mirroring
moves the heart shadow and reverses anatomical laterality, so the label semantics can genuinely
change. Rotation, scale and brightness jitter are safe; mirroring is not.

---

## 📈 Results

All numbers are on the 624-image held-out test set, at the threshold selected on validation
(0.50), and are reproducible with `make eval` (see `results/eval_test.json`).

| Model | Accuracy | ROC-AUC | NORMAL recall (= specificity) | PNEUMONIA recall |
| :--- | :---: | :---: | :---: | :---: |
| Majority class ("always pneumonia") | 62.5% | 0.500 | 0.0% | 100.0% |
| Logistic Regression + 32-bin histogram | 61.5% | 0.689 | 1.3% | 97.7% |
| Random Forest + 32-bin histogram | 78.2% | 0.880 | 50.4% | 94.9% |
| **ResNet-50 (fine-tuned)** | **92.1%** | **0.979** | **82.5%** | **98.0%** |

Confusion matrix: **TP=382, FP=41, TN=193, FN=8** — 49 errors out of 624.

**Reading the table honestly.** The Random Forest looks respectable at 78.2% accuracy — but its
NORMAL recall is **50.4%**, meaning it sends **half of all healthy patients** for unnecessary
follow-up. Its high pneumonia recall is an artefact of pneumonia being the majority class. The CNN
raises specificity to 82.5% **while also** lifting pneumonia recall to 98.0%.

**A note on reproducibility.** `torch.backends.cudnn.deterministic` is disabled by default in
PyTorch, so repeated evaluations can disagree on borderline images: re-running the same checkpoint
moved 1–3 of 624 predictions in my tests. `make eval` therefore runs with cuDNN autotuning off;
`results/eval_test.json` records the canonical run this README quotes.

---

## 🔍 Explainability: does the heat-map actually explain?

Grad-CAM is easy to render and easy to over-claim. This project treats the heat-map as a
**hypothesis to be tested**: if the highlighted pixels really are the evidence, masking them should
change the model's answer.

**Deletion test.** For each image the CAM is computed for the class the model predicted, the
top-k% of activated pixels are replaced with the image mean, and the model is re-run. The metric is
the drop in **p(predicted class)**.

> Replacing with the *mean* (not black) matters: a black patch is out-of-distribution and would
> tank the score regardless of what the model learned, which would make the test meaningless.

Results on a random sample of 80 test images (seed 0), by true label:

| Masked share | NORMAL images | PNEUMONIA images |
| :---: | :---: | :---: |
| 10% | **+0.271** | **+0.024** |
| 20% | +0.289 | +0.117 |
| 30% | +0.349 | +0.260 |

**What this shows.** For NORMAL predictions the evidence is **concentrated**: removing 10% of the
activated area already costs 27 points of confidence, and masking more changes little. For
PNEUMONIA predictions the score barely moves at 10% but falls steadily as the mask grows — the
evidence is **distributed** across the image (diffuse bilateral opacity), which a 14×14 CAM cannot
localise.

**Why that matters clinically.** The heat-map is a faithful explanation of *normal* decisions and a
weak localisation of *pneumonia* decisions. Claiming "the model looks where the disease is" from
looks alone would have been wrong. The honest reading is: this CAM is good enough to audit why a
case was called clear, and not good enough to guide a radiologist's eye to a lesion.

---

## 🔬 Does it cheat? The border test

Chest X-ray datasets often contain burned-in laterality markers ("L"/"R"), text and scanner
borders. A model can learn those instead of the lungs and still report high accuracy — the classic
shortcut-learning failure mode. The cheapest honest check: crop the outer 6% of every test image
and re-measure.

| Variant | Accuracy | ROC-AUC | NORMAL recall | PNEUMONIA recall |
| :--- | :---: | :---: | :---: | :---: |
| Baseline | 92.3% | 0.979 | 82.5% | 98.2% |
| Border removed | 83.9% | 0.965 | **58.1%** | 99.5% |

Removing the border costs **8 points of accuracy and 24 points of NORMAL recall**, while pneumonia
recall *improves*. Two explanations fit, and this experiment cannot separate them:

1. part of the model's "normal" evidence lives in framing/laterality artefacts rather than lung
   parenchyma, **or**
2. cropping is simply a distribution shift — the model never saw cropped images in training.

The definitive test is to retrain with random cropping augmentation and see whether the gap closes.
Until then, the claim "this model looks only at the lungs" is **not** supported, and I do not make
it. Raw numbers: `results/shortcut_test.json`.

---

## 🏗 Architecture

```
medical-xray-cv/
├── src/xray/                  # installable package — the only place logic lives
│   ├── config.py              # pydantic-settings, XRAY_* env vars
│   ├── preprocess.py          # decode + transform (train == serve, one source of truth)
│   ├── model.py               # ModelBundle: checkpoint -> predict / explain / model card
│   ├── explain.py             # Grad-CAM rendering + deletion test
│   ├── metrics.py             # threshold policy + binary metrics
│   ├── data.py                # manifest-backed dataset, train/eval transforms
│   ├── train.py               # reproducible training CLI   (xray-train)
│   ├── evaluate.py            # reproducible evaluation CLI (xray-eval)
│   ├── schemas.py             # pydantic request/response contract
│   ├── errors.py              # typed errors -> HTTP status codes
│   └── logging.py             # JSON logs with per-request correlation ids
├── api/main.py                # FastAPI app factory + routes + middleware
├── streamlit_app.py           # thin UI client: HTTP only, imports no torch
├── scripts/                   # prepare_data, download_weights, export_onnx
├── tests/                     # 62 tests, synthetic checkpoint, CPU-only
├── docker/requirements-api.txt
├── Dockerfile                 # runtime + ui stages
├── docker-compose.yml
├── results/                   # evaluation JSONs quoted in this README
└── notebooks/                 # exploration record (EDA, training, Grad-CAM walkthrough)
```

**Request flow.** The UI never loads a model: it posts a file to the API, which decodes with PIL,
applies the shared transform, runs the forward pass in a thread pool (keeping the event loop free
for `/healthz`), and returns JSON — PNG heat-maps arrive as base64.

| Endpoint | Purpose |
| :--- | :--- |
| `POST /predict` | probability, decision, latency |
| `POST /predict/batch` | up to 16 files; per-file errors instead of failing the batch |
| `POST /explain` | prediction + Grad-CAM PNG + deletion-test score |
| `GET /healthz` | liveness — never touches the model |
| `GET /readyz` | readiness — 503 with the reason if the checkpoint failed to load |
| `GET /model` | model card: version, threshold, held-out metrics |
| `GET /metrics` | in-process counters |

Interactive schema: `http://localhost:8000/docs`.

---

## 🚀 Quickstart

### Option A — locally (Python 3.11)

```bash
git clone https://github.com/momingaaaaaa/medical-xray-cv.git
cd medical-xray-cv

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # or /cpu
pip install -e ".[dev,ui]"

python scripts/download_weights.py    # 94 MB release asset, SHA-256 verified
uvicorn api.main:app --port 8000      # terminal 1
streamlit run streamlit_app.py        # terminal 2  -> http://localhost:8501
```

If GitHub release downloads are reset on your network, add `--proxy` (or export `HTTPS_PROXY`):

```bash
python scripts/download_weights.py --proxy http://127.0.0.1:8080
```

### Option B — Docker

```bash
python scripts/download_weights.py
docker compose up --build
# UI  http://localhost:8501   API  http://localhost:8000/docs
```

Model weights are **not** baked into the image; they are mounted read-only from `./models`.

### Smoke test without a browser

```bash
curl -s localhost:8000/readyz
curl -s -X POST localhost:8000/predict -F "file=@data/raw/test/PNEUMONIA/x.jpg" | python -m json.tool
```

---

## 🔁 Reproducibility

```bash
make data      # materialise 5,856 images from the HuggingFace mirror (~1.2 GB)
make train     # 8 epochs, fixed seed, writes models/resnet50_xray.pth + outputs/metrics.json
make eval      # held-out metrics + 20-image deletion test -> results/
make onnx      # optional export, verifies numerical parity with onnxruntime
```

- The **split** lives in `data/manifest.csv`, not in code, so training and evaluation cannot
  disagree about what is held out.
- `--seed` fixes Python/NumPy/PyTorch RNG; `--deterministic` disables cuDNN autotuning.
- The checkpoint carries its own threshold, image size, normalisation constants and metrics, so
  serving never has to guess or duplicate configuration.
- Training used ~12 minutes for 8 epochs on an RTX 5070 Laptop; CPU inference is ~0.4 s/image.

---

## 🧰 Engineering decisions

| Decision | Why |
| :--- | :--- |
| One `build_transform` for train and serve | transform drift is the most common silent accuracy killer in production |
| `ModelBundle` loaded once in the lifespan handler | 94 MB per request would dominate latency; one load is ~1 s |
| `run_in_threadpool` around inference | keeps `/healthz` responsive during a CPU-bound forward pass |
| App factory taking `Settings` | the test suite points the app at a throwaway checkpoint, no monkeypatching |
| Typed exceptions carrying HTTP codes | one handler renders `{"error": {code, message, request_id}}` consistently |
| Weights as a release asset + SHA-256 pin | `git clone` stays small; a corrupted download fails loudly instead of degrading silently |
| ONNX export as an *option* | `/predict` can drop torch; Grad-CAM needs gradients, so `/explain` stays on PyTorch — stated openly rather than hidden |
| numpy colormap instead of OpenCV | one dependency less; the container does not need libGL |
| Notebooks kept, logic moved out | the notebooks remain the exploration record, the package is the reproducible artefact |

**Known operational note.** The first `/explain` call in a fresh worker thread takes ~10 s
(one-off cuDNN handle initialisation); subsequent calls are ~70 ms on the RTX 5070. Warm the
service after deploy if you care about p99.

---

## 🧪 Development

```bash
pip install -e ".[dev]"
make check     # ruff check + ruff format --check + mypy + pytest --cov
pre-commit install
```

CI (`.github/workflows/ci.yml`) runs lint, types, tests with a coverage floor, and builds both
Docker images — the build is proven on a machine with Docker, so the GPU box (which has none) never
has to be.

**Tests are hermetic by design**: a tiny randomly-initialised ResNet-18 is saved as a checkpoint
with the real schema, so the suite needs no dataset, no weights and no GPU, and covers the model
contract, the HTTP layer (200/413/415/422/503 paths), the threshold policy and the training CLI
end-to-end.

---

## ⚠️ Limitations

- **Single public dataset, paediatric only.** 5,856 radiographs of children; not validated across
  sites, scanners, or adults. Prior shift between train (74.2% positive) and test (62.5%) is real.
- **Label noise.** This dataset's labels were extracted from radiology reports with NLP, not from a
  curated clinical endpoint.
- **Border shortcut not excluded** — see the border test above: part of the "normal" evidence may
  be framing artefacts. An informed reviewer should assume it until a crop-augmented retrain
  shows otherwise.
- **Pneumonia localisation is weak.** The deletion test shows the CAM under-localises pneumonia
  evidence (distributed opacities); it is only reliable for auditing normal predictions.
- **No live demo.** The Streamlit app runs locally (or via `docker compose`); a hosted instance is
  not provided because the checkpoint is 94 MB and inference wants a GPU.
- **Not a medical device.** Research and portfolio use only.

---

## 📚 Data & credits

- Dataset: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
  (Kermany et al.), mirrored on HuggingFace as `hf-vision/chest-xray-pneumonia`.
- Backbones: [`timm`](https://github.com/huggingface/pytorch-image-models).
- Grad-CAM: [`pytorch-grad-cam`](https://github.com/jacobgil/pytorch-grad-cam).

## License

MIT — see [LICENSE](LICENSE).
