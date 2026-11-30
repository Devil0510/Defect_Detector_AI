# AI-Based Steel Surface Defect Severity Estimation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Ultralytics YOLO](https://img.shields.io/badge/YOLO-v8%20%2F%2011-00FFFF.svg)](https://github.com/ultralytics/ultralytics)

A research-grade, reproducible, modular computer-vision and machine-learning pipeline for steel surface defect detection, quantitative feature extraction, deep neural severity estimation, Monte Carlo Dropout epistemic uncertainty quantification, and spatial Grad-CAM severity mapping using the NEU-DET (Northeastern University Surface Defect Database) benchmark.

> [!TIP]
> **Looking for a Client / Operator Guide?** See [**`CLIENT_README.md`**](CLIENT_README.md) for plain-English step-by-step instructions, parameters, model rationales, and output report interpretations.

---

> **Just want to run it on your own images?** See [HOW_TO_USE.md](HOW_TO_USE.md): where to upload images, how to run, and where the JSON results go.

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Scientific Principles & 2D Constraints](#2-scientific-principles--2d-constraints)
3. [Step-by-Step System Working & Pipeline Stages](#3-step-by-step-system-working--pipeline-stages)
4. [Environment Setup & Installation](#4-environment-setup--installation)
5. [How to Run Inference (Single Image & Batch Directory)](#5-how-to-run-inference)
6. [Training & Evaluation Workflows](#6-training--evaluation-workflows)
7. [Quantitative Benchmark Results](#7-quantitative-benchmark-results)
8. [Research Audit & Methodological Integrity](#8-research-audit--methodological-integrity)
9. [Repository Directory Layout](#9-repository-directory-layout)
10. [References & Acknowledgements](#10-references--acknowledgements)

---

## 1. Project Overview

Surface defect inspection is a vital quality assurance step in hot-rolled and cold-rolled steel manufacturing. Standard automated visual inspection systems typically stop at **binary classification** or **bounding box localization**. 

This project extends defect detection into **interpretable, quantitative defect severity estimation** by combining:
1. **Autonomous Object Detection**: Fast, high-accuracy localization across 6 industrial defect classes.
2. **Derived Weak Segmentation**: Bounding-box localized adaptive thresholding for contour extraction.
3. **Multi-Domain Feature Engineering**: 38-D vector = 30 geometric, intensity and GLCM/LBP texture descriptors + 8 bounding-box position values.
4. **Continuous & Ordinal Severity Scoring**: Exploratory Geometric Severity Index (EGSI) and Random Forest/XGBoost models.
5. **Deep Representation Learning**: Pretrained EfficientNet-V2 dual-head neural network.
6. **Epistemic Uncertainty Quantification**: Monte Carlo Dropout ($N=25$) providing 95% Credible Intervals and automated quality control triage flags.
7. **Spatial Degradation Mapping**: Gradient-weighted Class Activation Mapping (Grad-CAM) thermal heatmaps.

---

## 2. Scientific Principles & 2D Constraints

To maintain metallurgical and scientific validity:

- **2D Grayscale Constraint**: NEU-DET images are $200 \times 200$ pixel 2D grayscale surface images. This pipeline **does not fabricate** 3D depth, crack depth, physical volume, or absolute material loss in physical units ($\text{mm}/\mu\text{m}$) without physical scale calibration. All measurements are reported in pixel space or normalized image coordinates.
- **Severity vs Confidence**: Defect severity is **never** equated to detector confidence. Severity is grounded in physical geometric characteristics (defect area ratio, elongation/aspect ratio, circularity, local contrast, GLCM/LBP texture).
- **Epistemic Uncertainty & Quality Triage**: Predictions near class boundaries are quantified using Monte Carlo Dropout standard deviation $\sigma$. High-uncertainty samples ($\sigma > \tau$) are automatically flagged for mandatory human metallurgist review.

---

## 3. Step-by-Step System Working & Pipeline Stages

```text
                               Raw Steel Surface Image
                                         │
                   ┌─────────────────────┴─────────────────────┐
                   ▼                                           ▼
          [Stage 1: Detection]                       [Stage 1 (Alt): XML]
           YOLOv8n / YOLO11m                             Annotations
                   │                                           │
                   └─────────────────────┬─────────────────────┘
                                         ▼
                            [Stage 2: Derived Weak Mask]
                             Adaptive Otsu + Morphological
                                         │
                   ┌─────────────────────┴─────────────────────┐
                   ▼                                           ▼
       [Stage 3A: Handcrafted]                       [Stage 3B: Deep Vision]
     38 Quantitative Descriptors                     EfficientNet-V2 Dual-Head
    (Geometric, Intensity, Texture)                             │
                   │                                           │
                   ▼                                           ▼
      [Exploratory Geometric Index]               [Epistemic Uncertainty & Grad-CAM]
      - Low / Moderate / High / Critical          - MC Dropout Mean (μ) ± 1.96*σ
      - RF & XGBoost Severity Models              - Thermal Degradation Heatmaps
                   │                                           │
                   └─────────────────────┬─────────────────────┘
                                         ▼
                        [Stage 4: Diagnostic Visualization]
                         4-Panel Multi-Modal Explanation
```

### Stage 1: Autonomous Object Detection
- The input steel image is passed through a trained YOLO detector (`models/detector_yolo.pt`).
- Predicts bounding boxes $[x_{\min}, y_{\min}, x_{\max}, y_{\max}]$, class identities, and confidence scores across 6 classes: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`.

### Stage 2: Derived Weak Segmentation
- Crops the localized defect region of interest (ROI).
- Applies Gaussian smoothing, adaptive Otsu thresholding, and morphological opening/closing to isolate defect pixel masks.

### Stage 3A: Quantitative Handcrafted Feature Extraction
Builds a 38-dimensional feature vector per defect instance (`FEATURE_COLS_38` in `src/severity/multimodal_fusion.py`):
- **8 Bounding-box position values**: absolute `bbox_xmin/ymin/xmax/ymax` and their image-normalised copies. These encode *where* the defect is, not what it looks like (the normalised set is a rescaled duplicate of the absolute set for 200x200 images).
- **16 Geometric descriptors**: defect area, bbox area, area ratio, bbox fill ratio, perimeter, length, width, aspect ratio, circularity, compactness, eccentricity, orientation, solidity, extent, equivalent diameter, connected-component count.
- **8 Intensity descriptors**: mean, std, skewness, kurtosis, min, max, range, local contrast.
- **6 Texture descriptors**: GLCM contrast, correlation, energy, homogeneity, and LBP mean / std.

`DefectFeatureExtractor` itself returns the 30 morphology/intensity/texture descriptors; the 8 position values come from the detection box.

### Stage 3B: Deep Neural Severity & Uncertainty Estimation
- A cropped ROI tensor is passed to a dual-head **EfficientNet-V2** network.
- **Regression Head**: Predicts continuous severity score $\hat{S} \in [0, 100]$.
- **Classification Head**: Predicts 4 ordinal severity grades (`LOW`, `MODERATE`, `HIGH`, `CRITICAL`).
- **Monte Carlo Dropout Engine**: Keeps dropout active during inference ($p=0.3$) and computes $N=25$ stochastic forward passes, generating predictive mean $\mu_S$, variance $\sigma_S^2$, and 95% Credible Interval $[\mu - 1.96\sigma, \mu + 1.96\sigma]$.

### Stage 4: Grad-CAM Thermal Severity Heatmaps
- Computes gradients of the predicted severity score w.r.t the final convolutional feature maps of EfficientNet-V2.
- Generates a 2D activation heatmap indicating exactly which pixel clusters drive the severity score.

### Stage 5: Multi-Modal Diagnostic Visualization & CSV Reporting
- Produces a **4-Panel Diagnostic Figure** for every detected defect:
  1. *Localization*: Original image with bounding box & confidence.
  2. *Contour*: Derived weak segmentation mask overlay.
  3. *Thermal Heatmap*: Grad-CAM spatial degradation map.
  4. *Quality Panel*: Quantitative metrics, EGSI score, neural score with $\pm \sigma$ uncertainty interval, and Human Triage Status badge.
- Appends all results to a structured `predictions_summary.csv` table.

---

## 4. Environment Setup & Installation

### Prerequisites
- Linux / macOS / Windows
- Python 3.10, 3.11, or 3.12
- GPU (NVIDIA CUDA) optional; CPU fully supported and vectorized.

### Step 1: Clone Repository
```bash
git clone https://github.com/Devil0510/Defect_Detector_AI.git
cd Defect_Detector_AI
```

### Step 2: Create Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate

# Install all required packages (torch, ultralytics, pytest, ...)
pip install --upgrade pip
pip install -r requirements.txt
```

> [!NOTE]
> Every command below assumes the Python that has these packages installed. If you created
> `.venv`, activate it first; if you installed into your user/system Python instead, use plain
> `python3` and skip `.venv` entirely. A `.venv` that exists but was never `pip install`-ed will
> fail with `No module named 'torch'`. Check with `python3 -c "import torch, ultralytics"`.

### Step 3: Run System Check & Unit Tests
```bash
# Verify environment dependencies
python3 scripts/system_check.py

# Run unit tests
pytest tests/
```

---

## 5. How to Run Inference (Custom Data & Output Locations)

You can run inference on your own custom images or datasets by specifying your input image/directory path and desired output folder:

### Scenario A: Process a Single Image
Provide any image path via `--input_path` and target output folder via `--output_dir`:

```bash
python3 scripts/run_pipeline.py \
  --input_path /path/to/your/image.jpg \
  --detector_weights models/detector_yolo.pt \
  --neural_severity models/severity_efficientnet_v2.pt \
  --output_dir /path/to/your/output_folder
```

### Scenario B: Process an Entire Directory / Batch of Images
Pass any folder containing images to `--input_path` (or `-i`), and specify where visual reports and summary tables should be saved:

```bash
# Option 1: Unified pipeline CLI
python3 scripts/run_pipeline.py \
  --input_path /path/to/your/custom_dataset_folder \
  --detector_weights models/detector_yolo.pt \
  --neural_severity models/severity_efficientnet_v2.pt \
  --output_dir /path/to/your/output_reports_folder \
  --summary_csv /path/to/your/output_reports_folder/summary.csv

# Option 2: Dedicated Batch Analysis CLI (with progress bar, summary metrics, and recursive folder scanning)
python3 scripts/batch_analysis.py \
  -i /path/to/your/custom_dataset_folder \
  -o /path/to/your/output_reports_folder \
  --recursive \
  --use_clahe
```

### Scenario C: Interactive Prompt Mode
If you run without arguments, the script will interactively ask you to enter your data directory and output directory:
```bash
python3 scripts/batch_analysis.py
```

### Input & Output Parameter Reference

| Argument | Flag | Description | Example Value |
| :--- | :--- | :--- | :--- |
| **Input Data** | `--input_path` / `-i` | Absolute or relative path to a single image or image directory | `/home/user/my_steel_images/` |
| **Output Folder** | `--output_dir` / `-o` | Target directory where 4-panel diagnostic PNGs will be saved | `/home/user/my_inspection_results/` |
| **Summary CSV** | `--summary_csv` | CSV file path containing per-defect quantitative metrics | `/home/user/my_inspection_results/summary.csv` |
| **Severity Model** | `--severity_model_type` | Severity estimation architecture: `multimodal` (default), `efficientnet`, or `random_forest` | `multimodal` |
| **Multimodal Model** | `--multimodal_weights` | Path to trained multimodal dual-branch fusion checkpoint | `models/multimodal_severity_model.pt` |
| **Feature Scaler** | `--multimodal_scaler` | Path to zero-leakage training feature scaler | `models/multimodal_feature_scaler.json` |
| **Recursive Scan** | `--recursive` / `-r` | Recursively scan subdirectories for `.jpg`, `.png`, `.bmp`, `.tif` | Flag (`-r`) |
| **CLAHE** | `--use_clahe` | Apply Contrast Limited Adaptive Histogram Equalization | Flag (`--use_clahe`) |

#### Generated Output Artifacts:
1. **Summary CSV (`predictions_summary.csv` / `batch_summary.csv`)**:
   Contains per-defect metrics: `image_name`, `defect_class`, `detector_confidence`, `bbox_coordinates`, `defect_area_px`, `area_ratio_pct`, `aspect_ratio`, `circularity`, `local_contrast`, `severity_score`, `severity_grade`, `neural_severity_mean`, `neural_uncertainty_std`, `conformal_interval_width`, `qc_status`, `requires_human_triage`, and `diagnostic_report_path`.
2. **Visual Diagnostic Reports (`*_diagnostic.png`)**:
   High-resolution 4-panel multi-modal visual explanations (Original + BBox, Weak Segmentation Overlay, Grad-CAM Thermal Heatmap, and Quantitative Quality Badge).
3. **Specimen JSON Reports (`specimen_summary.json`)**:
   Structured per-specimen JSON files containing complete machine-readable inspection summaries.

---

### 5.4. Defect Diagnostic Assistant (LLM & Q&A)

A lightweight diagnostic assistant is included in [`scripts/defect_assistant.py`](scripts/defect_assistant.py) to interpret pipeline JSON reports (`specimen_summary.json`) and answer metallurgical inquiries.

```bash
# 1. Generate full diagnostic explanation from report
python3 scripts/defect_assistant.py \
    --report outputs/test_batch_output/single_defect_scratches/specimen_summary.json

# 2. Ask specific follow-up questions
python3 scripts/defect_assistant.py \
    --report outputs/test_batch_output/single_defect_scratches/specimen_summary.json \
    --ask "What are the recommended follow-up inspections?"

# 3. Interactive Q&A session
python3 scripts/defect_assistant.py \
    --report outputs/test_batch_output/single_defect_scratches/specimen_summary.json \
    --interactive

# 4. Optional local Ollama model (auto-falls back to rule-based engine if unavailable)
python3 scripts/defect_assistant.py \
    --report outputs/test_batch_output/single_defect_scratches/specimen_summary.json \
    --provider ollama --model llama3.2:1b
```

#### Core Assistant Safety Guarantees:
- **2D Morphological Proxy Disclaimer**: Always notes that severity is an exploratory 2D pixel proxy, not a 3D physical depth or structural measurement.
- **Fact vs Prediction Distinction**: Differentiates camera measurements from model predictions and literature hypotheses.
- **Unsupported Root-Cause Refusal**: Refuses to claim confirmed root causes from 2D images; specifies that definitive root cause requires cross-sectional metallography.
- **Triage Enforcement**: Never overrides pipeline triage flags or numerical outputs; strictly recommends mandatory human review whenever flagged.
- **Graceful Offline Fallback**: Operates 100% offline with zero external API dependencies via its built-in metallurgical knowledge base.

---

## 6. Training & Evaluation Workflows

### 1. Dataset Inspection & Stratified Splitting
```bash
# Audit raw dataset and generate distribution plots
python3 scripts/inspect_dataset.py --data_dir data/raw/NEU-DET

# Create zero-leakage stratified splits (70% train / 15% val / 15% test)
python3 scripts/create_splits.py --data_dir data/raw/NEU-DET --seed 42

# Convert VOC XML annotations to YOLO format
python3 scripts/convert_annotations.py
```

### 2. YOLO Object Detector Training & Evaluation
```bash
# Train YOLO detector
python3 scripts/train_detector.py --model_variant yolov8n.pt --epochs 15 --batch_size 32

# Evaluate on held-out test split
python3 scripts/evaluate_detector.py --model_path models/detector_yolo.pt
```

### 3. Quantitative Feature Extraction & Severity Modeling
```bash
# Extract 38 geometric, intensity, and texture features across all defect instances
python3 scripts/extract_features.py

# Train Random Forest severity classifier on balanced quantile categories
python3 scripts/train_severity_model.py --model_type random_forest --output_model models/severity_rf.pkl

# Evaluate Random Forest severity model
python3 scripts/evaluate_severity.py --model_file models/severity_rf.pkl
```

### 4. EfficientNet-V2 Deep Severity & MC Dropout Evaluation
```bash
# Train EfficientNet-V2 neural severity model
python3 scripts/train_neural_severity.py --epochs 25 --batch_size 32

# Evaluate neural severity with Monte Carlo Dropout uncertainty estimation
python3 scripts/evaluate_neural_severity.py --model_path models/severity_efficientnet_v2.pt
```

### 5. Multimodal Severity Fusion Training & Evaluation
```bash
# Train dual-branch multimodal severity fusion model (EfficientNet-V2 + 38-D handcrafted features)
python3 scripts/train_multimodal_severity.py --epochs 30 --batch_size 32

# Comprehensive comparative benchmark on held-out test split (644 defects)
python3 scripts/evaluate_multimodal_severity.py
```

### 6. Feature Group Ablation Study
```bash
python3 scripts/run_ablation.py
```

---

## 7. Quantitative Benchmark Results

> [!IMPORTANT]
> **How to read the severity numbers.** NEU-DET has no human severity labels. The severity
> "ground truth" used for training and evaluation is the EGSI formula
> (`src/severity/index_calculator.py`), a weighted sum of four handcrafted features
> (`defect_area_px`, `length_px`, `local_contrast`, `glcm_contrast`). Those same features are
> inputs to the Random Forest and multimodal models, so high scores below mainly show that the
> models **reproduce the EGSI formula**, not that they predict physical or expert-judged severity.
> Removing the four target features (34-D ablation, Task 03) only raises fused MAE from 2.10 to
> 2.38, because the remaining geometric features are strongly correlated with them. Validating
> EGSI against expert metallurgist grades is outstanding work
> (see [`reports/research_audit/final_recommendation.md`](reports/research_audit/final_recommendation.md)).

### A. Object Detection Performance (Held-Out Test Set: 269 images, 643 defects)

| Detection Metric | YOLOv8n (`detector_yolo.pt`, default) | YOLO11m (`detector_yolo11m.pt`) |
| :--- | :---: | :---: |
| **mAP@0.5** | **0.690** | **0.708** |
| **mAP@0.5:0.95** | **0.382** | **0.395** |
| **Mean Precision** | **0.800** | **0.587** |
| **Mean Recall** | **0.593** | **0.695** |
| **Inference Latency** | **5.65 ms / image** | **42.4 ms / image** |

> The `per_class_map50` field in `reports/detection_metrics.json` and
> `reports/detection_yolo11m_metrics.json` actually contains per-class **AP@0.5:0.95** values
> (mislabeled; fixed in `scripts/evaluate_detector.py` for future runs, frozen files left as-is).

#### Per-Class AP@0.5 (YOLOv8n):
- **Patches (`patches`)**: **0.884 (88.4%)**
- **Scratches (`scratches`)**: **0.858 (85.8%)**
- **Pitted Surface (`pitted_surface`)**: **0.833 (83.3%)**
- **Inclusion (`inclusion`)**: **0.786 (78.6%)**
- **Rolled-in Scale (`rolled-in_scale`)**: **0.516 (51.6%)**
- **Crazing (`crazing`)**: **0.261 (26.1%)**

---

### B. Severity Estimation & Uncertainty Metrics (Held-Out Test Set: 644 defects)

Comparative benchmark evaluated on the identical held-out test partition (`data/splits/test.txt`, 644 defect instances) under defect-specific metallurgical weighting and zero-leakage preprocessing:

| Metric | Image-Only Baseline (EfficientNet-V2) | Feature-Only Baseline (Random Forest, 30-D) | Multimodal Fused Architecture (Dual-Branch 38-D) |
| :--- | :---: | :---: | :---: |
| **Continuous MAE** (out of 100) | 6.331 points | 3.853 points | **1.830 points** (-71.1% vs Image) |
| **Continuous RMSE** | 8.130 points | 4.668 points | **2.411 points** (-70.3% vs Image) |
| **Coefficient of Determination ($R^2$)** | 0.8176 | 0.9399 | **0.9840** (+0.1664 vs Image) |
| **Pearson Correlation ($r$)** | 0.9050 | 0.9732 | **0.9921** |
| **Spearman Rank Correlation ($\rho$)** | 0.8873 | 0.9653 | **0.9924** |
| **Ordinal Classification Accuracy** | 71.27% | **94.10%** | **92.39%** (+21.1% vs Image) |
| **Quadratic Weighted Kappa (QWK)** | 0.8330 | **0.9694** | **0.9613** (+0.1283 vs Image) |
| **Ordinal Macro F1** | 0.7350 | **0.9393** | **0.9237** (+0.1887 vs Image) |
| **Epistemic Uncertainty ($\sigma$)** | ±2.710 points | N/A (Deterministic) | **±1.323 points** |
| **95% Conformal Prediction Width** | 23.9–65.0 points | N/A | **11.49 points** (95.96% empirical coverage) |

---

## 8. Research Audit & Methodological Integrity

A comprehensive series of scientific audits is documented in [`reports/research_audit/`](reports/research_audit/README.md):
- **[Metric Reconciliation Report](reports/research_audit/metric_reconciliation.md)**: Full trace explaining the discrepancy between initial presentation figures (96.12% RF, 3.93 EffNet MAE) and production metrics (94.10% RF, 12.31 EffNet MAE) due to defect-specific weighting and unretrained checkpoints.
- **[Implementation Status Audit](reports/research_audit/implementation_status_audit.md)**: Real codebase verification matrix for multimodal fusion, external datasets (GC10-DET, Severstal), robustness testing, Grad-CAM, batch reporting, and LLM assistant.
- **Surrogate vs Ground Truth**: Handcrafted ML classifiers learn surrogate emulation of the continuous geometric severity index formula rather than independent physical truth.
- **Grade Thresholds**: Severity categories use fixed thresholds ($S < 25$ Low, $25 \le S < 45$ Moderate, $45 \le S < 62$ High, $S \ge 62$ Critical). On the 4,126 NEU-DET instances these fall at about the 26th, 52nd and 90th percentiles, so Critical holds ~10% of defects. Recalibrating from the earlier thresholds raised Critical recall from 20% to 90%+.
- **2D Geometric Proxy**: The severity index is an exploratory geometric formula computed from 2D pixel measurements. It is not derived from industrial metallographic standards that require 3D depth gauges or physical instruments. All scores are documented as research proxies, not ground-truth physical severity.

---

## 9. Repository Directory Layout

```
Defect_Detector_AI/
├── README.md                    # Master documentation & guide
├── requirements.txt             # Python package dependencies
├── pyproject.toml               # Project metadata & pytest configuration
├── .gitignore                   # Git exclusion rules
├── configs/                     # Dataset, QC triage, explainability, robustness & manifest configs
│   ├── dataset.yaml
│   ├── yolo_dataset.yaml
│   ├── qc_triage_config.json
│   ├── explainability_config.json
│   ├── robustness_ablation_config.json
│   ├── deepseek_config.example.json
│   └── final_manifest.json      # SHA-256 freeze manifest (52 assets)
├── data/
│   ├── raw/NEU-DET/             # Original 1,770 images & XML annotations
│   ├── interim/labels/          # Converted YOLO text annotations
│   ├── interim/yolo/            # Standardized YOLO train/val/test splits
│   ├── processed/               # defect_features.csv (38 extracted descriptors)
│   └── splits/                  # Zero-leakage train/val/test split files
├── src/
│   ├── data/                    # XML parser, validator, stratified splitter
│   ├── detection/               # YOLO training wrappers and inference adapter
│   ├── segmentation/           # Weak ROI adaptive Otsu segmenter
│   ├── features/                # 38 geometric, intensity, and texture extractors
│   ├── severity/                # Severity index, ML models, EfficientNet-V2, MC Dropout
│   ├── evaluation/              # Ordinal classification and regression metrics
│   ├── pipeline/                # Integrated inference + JSON/PDF export engine
│   ├── assistant/               # Report interpreter / LLM assistant (rule-based, Ollama, DeepSeek)
│   ├── utils/                   # Logger and config helpers
│   └── visualization/          # Multi-panel explainer and Grad-CAM heatmap engine
├── scripts/
│   ├── system_check.py          # Environment diagnostics
│   ├── inspect_dataset.py       # Dataset audit and distribution plots
│   ├── create_splits.py         # Deterministic split generator
│   ├── convert_annotations.py   # XML to YOLO converter
│   ├── train_detector.py        # YOLO object detector trainer
│   ├── evaluate_detector.py     # YOLO test split evaluator
│   ├── extract_features.py      # Quantitative feature extraction pipeline
│   ├── train_severity_model.py  # Random Forest / XGBoost trainer
│   ├── evaluate_severity.py     # Severity test evaluator
│   ├── train_neural_severity.py # EfficientNet-V2 deep severity trainer
│   ├── evaluate_neural_severity.py # Neural severity & uncertainty evaluator
│   ├── run_ablation.py          # Feature group ablation study
│   ├── train_multimodal_severity.py / evaluate_multimodal_severity.py
│   ├── evaluate_uncertainty.py  # Task 02: MC Dropout, conformal, QC triage
│   ├── evaluate_robustness_ablation.py  # Task 03
│   ├── evaluate_explainability.py       # Task 04: Grad-CAM pointing game, occlusion, IG
│   ├── batch_analysis.py        # Batch folder inference with specimen JSON reports
│   ├── run_inspection_gui.py    # Local web GUI (http://127.0.0.1:8080)
│   ├── defect_assistant.py      # Q&A over specimen_summary.json
│   ├── generate_final_manifest.py / verify_manifest_integrity.py
│   └── run_pipeline.py          # Unified autonomous end-to-end inference CLI
├── models/                      # Trained model checkpoints (.pt, .pkl)
├── reports/                     # Quantitative JSON benchmark reports & figures
│   └── research_audit/          # 9-report scientific methodological audit
├── outputs/                     # Visual explanation reports & predictions summary CSV
└── tests/                       # Pytest unit test suite
```

---

## 10. References & Acknowledgements

1. **NEU-DET Dataset**: K. Song and Y. Yan, *"A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defect detection,"* Applied Surface Science, vol. 285, pp. 858-864, 2013.
2. **YOLO Architecture**: J. Redmon, A. Farhadi, et al., Ultralytics YOLOv8/YOLO11 framework.
3. **EfficientNet-V2**: M. Tan and Q. V. Le, *"EfficientNetV2: Smaller Models and Faster Training,"* ICML 2021.
4. **Monte Carlo Dropout**: Y. Gal and Z. Ghahramani, *"Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning,"* ICML 2016.
5. **Grad-CAM**: R. R. Selvaraju et al., *"Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization,"* ICCV 2017.
