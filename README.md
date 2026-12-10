# 🫁 Chest X-Ray Pneumonia Detection (ResNet-50 + Grad-CAM)

**English** | [简体中文](README_zh.md)

An end-to-end computer-vision system that flags pneumonia on chest radiographs — and shows a radiologist **where it looked**. A ResNet-50 fine-tuned with transfer learning is benchmarked against a handcrafted-feature baseline, then made auditable with **Grad-CAM** heatmaps and shipped as an interactive **Streamlit** app.

---

## 🎯 Problem Statement

Pneumonia screening from a chest X-ray is a decision problem where the two error types are **not** equally costly:

- A **missed pneumonia (false negative)** delays antibiotics and can be fatal.
- A **false alarm (false positive)** triggers extra imaging, cost, and anxiety — but is recoverable.

So the model is tuned to hold **recall above 95%**, and the specificity given up to reach it is reported honestly. Accuracy alone is meaningless here: with pneumonia at 62.5% of the test set, "always pneumonia" already scores 62.5%.

There is a second, harder requirement: a clinician will not act on a black box. Every prediction must come with a **localisation of evidence**, which is what Grad-CAM provides.

---

## 📊 Dataset

**Chest X-Ray Images (Pneumonia)** — 5,856 paediatric chest radiographs, two classes: `NORMAL` and `PNEUMONIA`.

| Split | NORMAL | PNEUMONIA | Total | Pneumonia % |
| :--- | :---: | :---: | :---: | :---: |
| Train | 1,147 | 3,300 | 4,447 | 74.2% |
| Validation | 202 | 583 | 785 | 74.3% |
| Test (holdout) | 234 | 390 | 624 | 62.5% |
| **Total** | **1,583** | **4,273** | **5,856** | **73.0%** |

**Two deliberate decisions about the split:**

1. The official Kaggle split ships a **16-image validation set** — statistically useless. We keep the official test set untouched (for comparability with published work) and re-split train+val 85/15 **with stratification**, giving a usable 785-image validation set.
2. Note the **prior shift**: train is 74.2% pneumonia but test is 62.5%. Test accuracy is therefore not comparable to train accuracy, and all results below are reported per class.

Raw images vary from **384×127 to 2916×2713** pixels, so resizing and normalisation are mandatory rather than cosmetic.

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

**Why ResNet-50?** A plain very-deep CNN suffers from vanishing gradients: repeated Jacobian multiplication drives the backprop signal toward zero. A residual block computes `H(x) = F(x) + x`, and that identity term contributes a `+1` to the gradient — a lossless "gradient highway" that lets 50+ layers train stably.

**Augmentation discipline (the classic interview trap).** Augmentation is applied to the **training set only**; validation and test receive deterministic resize + normalisation. Applying augmentation to the eval sets leaks information and inflates metrics.

**Why no horizontal flip?** A chest radiograph is *not* left-right symmetric in pathology. Mirroring moves the heart shadow and reverses anatomical laterality, so the label semantics can genuinely change. Rotation, scale and brightness jitter are safe; mirroring is not.

---

## 📈 Results

All numbers are on the 624-image held-out test set.

| Model | Accuracy | ROC-AUC | NORMAL recall (= specificity) | PNEUMONIA recall |
| :--- | :---: | :---: | :---: | :---: |
| Majority class ("always pneumonia") | 62.5% | 0.500 | 0.0% | 100.0% |
| Logistic Regression + 32-bin histogram | 61.5% | 0.689 | 1.3% | 97.7% |
| Random Forest + 32-bin histogram | 78.2% | 0.880 | 50.4% | 94.9% |
| **ResNet-50 (fine-tuned)** | **92.0%** | **0.980** | **81.2%** | **98.5%** |

**Reading the table honestly.** The Random Forest looks respectable at 78.2% accuracy — but its NORMAL recall is **50.4%**, meaning it sends **half of all healthy patients** for unnecessary follow-up. Its high pneumonia recall is an artefact of pneumonia being the majority class. The CNN nearly doubles specificity to 81.2% **while also** lifting pneumonia recall to 98.5% (catching 384 of 390 cases).

Training took **716 s** for 8 epochs; best checkpoint at epoch 7 (validation ROC-AUC 0.9950).

---

## 🔍 Grad-CAM: making the decision auditable

Grad-CAM weights each feature map of `layer4[-1]` (14×14 resolution) by the gradient of the pneumonia logit, producing a coarse map of the evidence the network used.

![Grad-CAM on pneumonia cases](assets/gradcam_pneumonia.png)

Activations concentrate on **lung fields and perihilar/lower zones**, not on borders, text markers or the spine — the regions where consolidation actually appears in these images.

**Deletion test (faithfulness check).** If the highlighted region truly drives the prediction, masking it must hurt the prediction more than masking random pixels:

| Intervention | Mean drop in p(pneumonia) |
| :--- | :---: |
| Occlude top-10% Grad-CAM pixels | **0.066** |
| Occlude 10% random pixels | 0.025 |

CAM-guided occlusion degrades the score **2.6×** more than random occlusion. The absolute drop is modest because occluding with mean intensity only partially removes evidence — a 14×14 map is coarse by construction.

---

## ❌ Error analysis

| | Count | Share of test set |
| :--- | :---: | :---: |
| Correct | 576 | 92.3% |
| **False negatives** (pneumonia missed) | **7** | 1.1% |
| False positives (normal flagged) | 41 | 6.6% |

The error profile matches the intended operating point: **too few missed cases, at the cost of more false alarms**. Flipping the threshold trades one for the other; the choice is a clinical policy decision, not a modelling one.

---

## 📂 Project Structure

```text
medical-xray-cv/
├── data/
│   ├── raw/                          # 5,856 images (git-ignored, ~1.2 GB)
│   ├── raw_parquet/                  # original parquet shards (git-ignored)
│   └── manifest.csv                  # relpath / split / label / dimensions
├── models/
│   └── resnet50_xray.pth             # fine-tuned checkpoint, 94 MB (git-ignored)
├── notebooks/
│   ├── 01_eda_and_baseline.ipynb     # dataset audit, average images, histogram baseline
│   ├── 02_transfer_learning_resnet50.ipynb  # fine-tuning, threshold sweep, evaluation
│   └── 03_gradcam_explainability.ipynb      # Grad-CAM, deletion test, error analysis
├── scripts/
│   └── prepare_data.py               # download + stratified re-split
├── assets/
│   └── gradcam_*.png                 # explainability galleries
├── app.py                            # Streamlit inference app
├── requirements.txt
├── README.md                         # English documentation
└── README_zh.md                      # Chinese documentation
```

---

## 🚀 How to Run Locally

1. **Clone the repository**

   ```bash
   git clone https://github.com/momingaaaaaa/medical-xray-cv.git
   cd medical-xray-cv
   ```

2. **Create the environment**

   ```bash
   conda create -n cv_env python=3.11 -y
   conda activate cv_env
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements.txt
   ```

   > **RTX 50-series (Blackwell / sm_120) users:** the `cu128` build above is required. Installing plain `pip install torch` silently gets a CPU-only wheel.

3. **Prepare the data** (~1.2 GB download, no Kaggle token needed)

   ```bash
   python scripts/prepare_data.py
   ```

4. **Reproduce the experiments** — run the notebooks in order: `01` → `02` → `03`. Notebook 02 exports `models/resnet50_xray.pth`.

5. **Launch the app**

   ```bash
   streamlit run app.py
   ```

   Upload an X-ray (or click *Use a random test image*) to get the prediction, the probability, and the Grad-CAM overlay side by side. A batch tab scores multiple images and exports CSV.

---

## ⚠️ Limitations & Disclaimer

- Trained on a **single public dataset** of paediatric radiographs; not validated across sites, scanners, or adult populations. Performance will drop out of distribution.
- Grad-CAM gives **coarse localisation**, not lesion segmentation — it should not be read as a bounding box.
- The dataset carries known label noise and an unusual 62.5% test prior, which flatters accuracy.
- **This is a research / portfolio project, not a medical device.** It must never be used for clinical diagnosis.

---

## 🙏 Acknowledgements

- Dataset: Kermany, D. S., Goldbaum, M., Cai, W., et al. (2018). *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning.* Cell, 172(5), 1122–1131. Distributed via [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).
- Backbone: ResNet (He et al., 2015), loaded through [`timm`](https://github.com/huggingface/pytorch-image-models).
- Grad-CAM: Selvaraju et al. (2017), via [`pytorch-grad-cam`](https://github.com/jacobgil/pytorch-grad-cam).
