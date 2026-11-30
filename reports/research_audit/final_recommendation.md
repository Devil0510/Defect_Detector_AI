# Final Research Audit Recommendation

## 1. Overall Project Classification

```text
STATUS: YELLOW (Strong Engineering Implementation — Significant Methodological Work Required)
```

---

## 2. Executive Assessment

| Research Dimension | Grade | Assessment Summary |
| :--- | :---: | :--- |
| **Software Engineering & Modularity** | **A** | Clean directory structure, robust XML parser, automated validator, unit tests passing, logging handlers, and configuration management. |
| **Data Integrity & Zero Leakage** | **A** | Deterministic stratified splitting (70/15/15) with zero image overlap and no cross-partition data leakage. |
| **Feature Extraction Depth** | **A-** | Comprehensive extraction of 38 quantitative geometric, intensity, and GLCM/LBP texture descriptors. |
| **Object Detection Stage** | **Incomplete** | YOLO detector weights have not been trained/evaluated; currently relying on ground truth XML bounding boxes. |
| **Derived Segmentation** | **B** | Functional ROI thresholding engine, but lacks quantitative evaluation due to absence of pixel-level ground truth in NEU-DET. |
| **Severity Methodology** | **C+** | High accuracy (97.98%) represents surrogate reconstruction of a deterministic heuristic index rather than independent physical severity prediction. Severe class imbalance on Critical defects (20% recall). |

---

## 3. Why the Project is Classified as YELLOW (Not Green or Red)

### Why NOT Red:
- The codebase does **not** contain scientific fraud, fabricated depth metrics, or falsified standard citations.
- The software engineering is clean, fully reproducible, and completely free of data leakage.
- The 38 extracted features are genuine physical/visual measurements of planar surface disruption.

### Why NOT Green:
- The 97.98% severity prediction accuracy is **circular surrogate modeling** (fitting features to an index calculated directly from those same features).
- The autonomous neural object detector (YOLO) has not yet been trained or evaluated.
- The Critical severity category is severely degraded (20% recall) due to arbitrary thresholding and extreme class imbalance.

---

## 4. Actionable Roadmap: Advancing from YELLOW to GREEN

To achieve a defensible, publication-grade undergraduate research paper/project:

```text
┌────────────────────────────────────────────────────────┐
│ STEP 1: Train & Evaluate YOLO Detector (Phase 2 & 3)   │
│ - Train YOLOv8n / YOLOv11n on train split              │
│ - Evaluate mAP@0.5, mAP@0.5:0.95, per-class AP on test │
│ - Quantify error propagation from detector to features │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│ STEP 2: Methodological Reframing of Severity           │
│ - Clearly document index as "Exploratory Geometric     │
│   Severity Index (EGSI)" proxy                         │
│ - Recalibrate category thresholds via empirical        │
│   quantiles (25%, 50%, 75%) to balance classes         │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│ STEP 3: Domain Expert / Metallurgical Calibration      │
│ - Grade a representative sample of 100 test images     │
│   via domain grading rubric                            │
│ - Compute Spearman rank correlation between EGSI and   │
│   human domain perception                              │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│ STEP 4: Full End-to-End System Evaluation (GREEN)      │
│ - Image -> YOLO Box -> Weak Mask -> Features -> EGSI   │
│ - Final thesis/paper with transparent limitations      │
└────────────────────────────────────────────────────────┘
```

---

## Status Update — 2026-11-27

This audit was written before Tasks 01–06 were completed. Progress against the roadmap above:

| Roadmap Step | Status | Evidence |
| :--- | :---: | :--- |
| **Step 1 — Train & evaluate YOLO** | **Done** | `models/detector_yolo.pt` (YOLOv8n, mAP@0.5 = 0.690) and `models/detector_yolo11m.pt` (mAP@0.5 = 0.708); `reports/detection_metrics.json`, `reports/detection_yolo11m_metrics.json`. Weakest classes: crazing (AP@0.5 = 0.26) and rolled-in scale (0.52). |
| **Step 2 — Reframe severity as EGSI, recalibrate thresholds** | **Done** | Index documented as an exploratory proxy; thresholds 25/45/62 sit at roughly the 26th/52nd/90th percentiles (Critical ≈ 10% of instances). |
| **Step 3 — Expert metallurgical calibration** | **Not started** | No expert grades exist. This is the only remaining blocker to a GREEN classification. |
| **Step 4 — End-to-end system evaluation** | **Done (engineering)** | `reports/stage5_end_to_end_validation_report.md`; image → YOLO → mask → features → severity → uncertainty → export runs end-to-end. |

**Remaining caveat:** the multimodal fusion model (MAE 1.83, R² 0.984) is trained and evaluated against the
EGSI formula, whose four inputs are also among its 38 tabular features, so its scores are still
surrogate reconstruction (see Task 03 34-D ablation: MAE 2.10 → 2.38). **Classification remains YELLOW until Step 3 is completed.**
