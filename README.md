# FFR-Estimation

## Non-Invasive Fractional Flow Reserve Estimation using Deep Learning on Intermediate Left Anterior Descending Coronary Artery Lesion Angiography Images

[![CI](https://github.com/MehradAria/FFR-Estimation/actions/workflows/ci.yml/badge.svg)](https://github.com/MehradAria/FFR-Estimation/actions/workflows/ci.yml)
[![DOI](https://img.shields.io/badge/DOI-10.1038%2Fs41598--024--52360--5-blue)](https://doi.org/10.1038/s41598-024-52360-5)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-green)](https://www.python.org/)
[![License: LGPL v2.1](https://img.shields.io/badge/License-LGPL_v2.1-blue.svg)](LICENSE)

Companion codebase for **Arefinia et al., *Scientific Reports* 14(1), 1818 (2024)**. This repository implements an end-to-end transfer-learning pipeline to classify intermediate (50%–70% stenosis) left anterior descending (LAD) coronary artery angiography images into two physiological categories:

- **`FFRH`** (`FFR > 80`, i.e., `FFR > 0.80` — hemodynamically non-significant / negative)
- **`FFRL`** (`FFR ≤ 80`, i.e., `FFR ≤ 0.80` — hemodynamically significant / ischemic / positive)

In the published study, 3,625 frames from 41 patients' coronary angiography films were evaluated across **nine** pre-trained CNN feature extractors (`DenseNet121`, `DenseNet169`, `DenseNet201`, `InceptionResNetV2`, `VGG16`, `VGG19`, `ResNet50V2`, `Xception`, and `MobileNetV3Large`). **`DenseNet169`** achieved the best test performance:

| Metric | Value (`DenseNet169`, published paper) |
|---|---:|
| AUC | 0.81 |
| Accuracy | 0.81 |
| Sensitivity (`FFR > 80` class recall) | 0.86 |
| Specificity (`FFR ≤ 80` class recall) | 0.75 |
| Precision | 0.82 |
| F1-score | 0.84 |

> **Note on Backbones:** The previous README listed ten networks (including `InceptionV3`). The published *Scientific Reports* Abstract and Table 5 evaluate **nine** networks (without `InceptionV3`). All nine published networks form the default benchmark suite; `InceptionV3` remains available as an optional extra entry in `BACKBONE_REGISTRY`.

> **Clinical Disclaimer:** This software is provided strictly for **research and educational purposes**. It is not a medical device and is not cleared or validated for clinical diagnosis or patient treatment decisions.

---

## Model Architecture

<p align="center">
  <a href="https://github.com/MehradAria/FFR-Estimation">
    <img src="model.png" alt="Non-Invasive Fractional Flow Reserve Estimation Pipeline">
  </a>
</p>

1. **Preprocessing:** Decoding (PNG/JPEG/BMP/GIF) → channel-wise histogram equalization (pure TensorFlow CDF, replacing EOL `tensorflow-addons`) → resizing (`380 × 380`) → normalization (`unit_scale` `[0, 1]` matching the published notebook, or configurable `backbone` `preprocess_input`) → training-only augmentation (rotation, translation, zoom, contrast).
2. **Feature Extraction Block:** Pre-trained ImageNet CNN backbone with global average pooling (`DenseNet169` default).
3. **Classification Block:** `BatchNorm → Dense(512, ReLU, L1L2) → BatchNorm → Dropout(0.2) → Dense(256, ReLU) → BatchNorm → Dense(2, Softmax)`.
4. **Two-Phase Training:** Frozen-backbone warmup with cosine annealing, followed by stage-aware fine-tuning with `ReduceLROnPlateau`, `.keras` checkpointing, and early stopping.
5. **Explainability:** Non-mutating native `tf.GradientTape` **Grad-CAM**, **Grad-CAM++** (Chattopadhay et al., 2018), and **Score-CAM**.

---

## Project Structure

```text
FFR-Estimation/
├── .github/workflows/ci.yml   # Ruff, mypy, pytest, and synthetic demo CI (Py 3.11/3.12)
├── configs/default.yaml       # Paper-aligned DenseNet169 configuration
├── src/ffr_estimation/
│   ├── config.py              # Validated dataclass configs + YAML/JSON I/O
│   ├── reproducibility.py     # Global seeding, op determinism, strategy & mixed precision
│   ├── data.py                # Discovery, patient-grouped splits, equalization, tf.data, synthetic demo
│   ├── models.py              # 9+1 backbone registry, build_model, stage-aware fine_tune, FFRClassifier
│   ├── schedules.py           # Keras-3 CosineAnnealingScheduler (optional warm restarts)
│   ├── training.py            # Two-phase training, K-fold CV, multi-backbone benchmark
│   ├── evaluation.py          # Continuous-probability ROC/AUC + 95% bootstrap CI + p-value
│   ├── explainability.py      # Non-mutating Grad-CAM, Grad-CAM++, Score-CAM
│   ├── visualization.py       # Headless-safe EDA, curves, confusion matrix, ROC, CAM plots
│   └── cli.py                 # `ffr-estimation` CLI entry point
├── tests/                     # Unit & end-to-end integration test suite
├── FFR-Estimation.ipynb       # Modernized companion notebook (root path preserved)
├── model.png                  # Pipeline diagram
├── pyproject.toml             # PEP 621 package metadata & tool configuration
└── requirements.txt           # Runtime dependencies
```

---

## Installation

Requires **Python 3.10+** and TensorFlow 2.16+ (Keras 3).

```bash
git clone https://github.com/MehradAria/FFR-Estimation.git
cd FFR-Estimation

# Standard / GPU environment
pip install -e ".[dev,notebook]"

# CPU-only environment (avoids downloading CUDA wheels)
pip install "tensorflow-cpu>=2.16,<3.0"
pip install --no-deps -e .
pip install numpy pandas scikit-learn scipy matplotlib seaborn PyYAML Pillow
```

---

## Quickstart

### 1. Synthetic Smoke Test (No Clinical Data Required)

Generates clearly labeled **procedural geometric test images** (not clinical data) and verifies the full train → evaluate → predict → Grad-CAM/Grad-CAM++/Score-CAM pipeline:

```bash
ffr-estimation demo --output-dir outputs/demo --image-size 96 --epochs-p1 1 --epochs-p2 1 --backbone MobileNetV3Large --no-pretrained
```

### 2. Training on Your Dataset

Organize images as `<root>/<class>/<image>` (`FFRH` and `FFRL`), and **strongly recommended**, provide a `metadata.csv` with columns `split,path,label,patient_id` so multiple frames from the same patient never leak across train/validation/test splits:

```bash
ffr-estimation train \
  --config configs/default.yaml \
  --train-dir data/Train \
  --test-dir data/Test \
  --metadata-csv data/metadata.csv \
  --output-dir outputs/densenet169
```

### 3. K-Fold Cross-Validation & Multi-Backbone Benchmarking

```bash
# 5-fold patient-grouped stratified CV
ffr-estimation cv --config configs/default.yaml --train-dir data/Train --metadata-csv data/metadata.csv --folds 5

# Benchmark all 9 published backbones on identical splits
ffr-estimation benchmark --config configs/default.yaml --train-dir data/Train --test-dir data/Test --metadata-csv data/metadata.csv
```

### 4. Evaluation, Inference & Explainability

```bash
ffr-estimation evaluate --model outputs/densenet169/best_model.keras --test-dir data/Test --output-dir outputs/eval
ffr-estimation predict  --model outputs/densenet169/best_model.keras --image path/to/angiogram.png
ffr-estimation explain  --model outputs/densenet169/best_model.keras --image path/to/angiogram.png --method all --output-dir outputs/maps
```

### 5. Python API

```python
from ffr_estimation import FFRClassifier

classifier = FFRClassifier.from_saved("outputs/densenet169/best_model.keras")
results = classifier.predict(["path/to/angiogram.png"])
print(results[0].class_name, results[0].probabilities, results[0].is_ischemic)
```

---

## Testing & Code Quality

```bash
ruff check src tests
ruff format --check src tests
mypy src/ffr_estimation
pytest -v --cov=ffr_estimation --cov-report=term-missing
```

---

## Bug Fixes & Modernization vs. Original Published Notebook

In v2.0.0, the original single-file notebook (2021/2023 Kaggle export) was audited and refactored to resolve the following issues:

| Area | Original Notebook Issue | Fix in v2.0.0 |
|---|---|---|
| Training split | `model.fit(train_ds, validation_split=0.2)` crashes on `tf.data.Dataset` | Explicit leak-free `val_ds` with patient-grouped `StratifiedGroupKFold` / `GroupShuffleSplit` |
| Fine-tuning | `'block1' in layer.name` accidentally kept `block10`–`block19` frozen across DenseNet; ignored `OPTIMIZER` param | Regex-based stage boundaries (`unfreeze_from_stage`), explicit `optimizer`, separated backbone vs. head BN |
| Double scaling | `x = x / 255` applied to already `[0, 1]` float images at inference and CAM | Safe `load_image_array()` respecting `uint8` / `[0, 1]` / `[0, 255]` and optional `backbone` `preprocess_input` |
| ROC & AUC | `preds = np.round(preds, 0)` before `roc_auc_score` / `plot_roc_curve` on `.argmax()` | Continuous probabilities for ROC/AUC, plus bootstrap 95% CI, p-value, Sensitivity, Specificity, PPV, NPV |
| Explainability | `tf-keras-vis` with `clone=False` mutated `model.layers[-1].activation` to linear; hardcoded class `0`; RGB colorbar bug | Native non-mutating `tf.GradientTape` Grad-CAM, Grad-CAM++, and Score-CAM with accurate `[0, 1]` colorbars |
| Class chart & labels | Plotted `FFRH` twice; `int(parts[-2] == CLASSES)` tensor bug; `subfolder in filename` substring match | Exact parent-dir match, `tf.one_hot`, guarded class weights, fixed plot counts |
| Test determinism | `prepare_for_training(test_ds, False)` still shuffled `test_ds` | Validation/test datasets are never shuffled |
| Modernization | EOL `tensorflow-addons`, removed `experimental.preprocessing`, `Adam(lr, decay)`, `optimizer.lr`, Kaggle/TPU lock-in, `.h5`, `cm.jet` | TF 2.16+ / Keras 3 APIs, pure-TF histogram equalization, `.keras` format, CPU/GPU/TPU portable |
| Citation & DOI | README citation typo (`J. 2023; 37: 5113-5133`); notebook DOI `https://doi.org/X` | Verified *Scientific Reports* 14(1), 1818 (2024) citation and BibTeX |

> **Note:** Because fixing the `'block1'` fine-tuning freeze and continuous-probability ROC/AUC computation resolves real bugs in the original notebook, retraining on the private clinical cohort should be re-evaluated and compared against the published 2024 metrics rather than assumed identical.

---

## Data & Pre-trained Weights Availability

- **Clinical Dataset:** Due to Institutional Review Board policies and guidelines of Shahid Beheshti University of Medical Sciences (IR.SBMU.RETECH.REC.1401.665), the raw clinical angiography dataset cannot be publicly redistributed. Please contact the authors regarding authorized access requests.
- **Pre-trained Weights:** Fine-tuned clinical model weights are not currently hosted due to repository size / institutional constraints.

---

## Citation

If you use this codebase or reference our findings, please cite:

```bibtex
@article{arefinia2024noninvasive,
  title   = {Non-invasive fractional flow reserve estimation using deep learning on intermediate left anterior descending coronary artery lesion angiography images},
  author  = {Arefinia, Farhad and Aria, Mehrad and Rabiei, Reza and Hosseini, Azamossadat and Ghaemian, Ali and Roshanpoor, Arash},
  journal = {Scientific Reports},
  volume  = {14},
  number  = {1},
  pages   = {1818},
  year    = {2024},
  doi     = {10.1038/s41598-024-52360-5}
}
```

---

## License & Usage Terms

- **Source Code:** Licensed under the **GNU Lesser General Public License v2.1 (LGPL-2.1)** — see [LICENSE](LICENSE).
- **Clinical Dataset:** Not covered by the source-code license and may not be distributed without authorization from Shahid Beheshti University of Medical Sciences / the authors.
- **Contact:** `mehrad.aria[at]outlook.com` (M. Aria)
