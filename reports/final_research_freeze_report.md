# FINAL RESEARCH FREEZE REPORT — STAGE 2

**Project:** AI-Based Steel Surface Defect Severity Assessment  
**Milestone:** Task 06 — Final System Integration, Validation & Project Completion  
**Evaluator:** Senior ML Research Engineer & Scientific Integrity Auditor  
**Date of Freeze:** 2026-11-17  
**Freeze Status:** **PERMANENTLY FROZEN & CRYPTOGRAPHICALLY INDEXED**  
**Total Assets Frozen:** **52 Files** (235.04 MB)  
**Checksum Algorithm:** Cryptographic SHA-256 (64-character hexadecimal)  
**Reference Manifest:** [`configs/final_manifest.json`](file:///home/vaseem/PROJECT_DL/configs/final_manifest.json)  
**Integrity Audit Report:** [`reports/final_artifact_integrity_report.md`](file:///home/vaseem/PROJECT_DL/reports/final_artifact_integrity_report.md)  

---

## 1. Executive Summary & Purpose

In compliance with the scientific integrity protocols of Task 06, this report formally executes the **Final Research Freeze (Stage 2)** for the undergraduate research project *"AI-Based Steel Surface Defect Severity Assessment"*.

All experimental models, calibration layers, feature standardizers, dataset partitions, experimental metrics, diagnostic figures, and prompt templates developed across **Tasks 01 through 05** are now permanently frozen. No further training, hyperparameter alteration, weight modification, or split realignment will occur.

```mermaid
flowchart TD
    subgraph Manifest_Generation["Stage 2: Manifest Generation & Asset Lockdown"]
        Models["11 Model Weights & Scalers<br/>(multimodal_severity_model.pt, detector_yolo.pt)"]
        Configs["6 Configuration Specifications<br/>(qc_triage_config.json, explainability_config.json)"]
        Splits["6 Dataset Partition Lists<br/>(train.txt, val.txt, test.txt: 1,770 images)"]
        Metrics["17 Experimental Metric JSONs & CSVs<br/>(multimodal_comparison_metrics.json, explainability_summary.json)"]
        Figs["12 Publication Figures & Review Bundles<br/>(11 300-DPI Figures + task04_review_bundle.zip)"]
    end

    Models & Configs & Splits & Metrics & Figs --> SHA256["SHA-256 Cryptographic Hashing Engine"]
    SHA256 --> Manifest["configs/final_manifest.json (52 Assets, 235.04 MB)"]
    Manifest --> ReVerify["Independent Re-Verification Engine"]
    ReVerify --> Certified["100% Byte-for-Byte Certified Freeze"]
```

---

## 2. Computing Environment & Version Specifications

The complete research pipeline has been compiled, executed, and validated in the following computational environment:

| Property | Value / Specification |
| :--- | :--- |
| **Operating System** | Linux x86_64 (`6.11.0-26-generic`) |
| **Python Runtime** | Python 3.12.3 (GCC 13.3.0) |
| **PyTorch Version** | 2.13.0+cu130 (Deterministic CPU & CUDA inference compatible) |
| **Torchvision Version** | 0.28.0+cu130 |
| **Scikit-Learn Version** | 1.9.0 |
| **OpenCV Version** | 5.0.0 |
| **Ultralytics Version** | YOLOv8.0.0+ compatible |
| **Hardware Execution Mode** | CPU Primary Inference (Validated with zero CUDA driver dependencies) |
| **Freeze Timestamp (UTC)** | `2026-11-17T11:37:01.161544+00:00` |

---

## 3. Authoritative Scientific Results Index (Tasks 01–05)

The numerical results presented below represent the frozen experimental record. In accordance with non-destructive audit requirements, all metrics are extracted directly from authoritative JSON and CSV files:

### Task 01: Defect Detection & Multimodal Severity Estimation
*Reference: [`reports/multimodal_comparison_metrics.json`](file:///home/vaseem/PROJECT_DL/reports/multimodal_comparison_metrics.json), [`reports/detection_metrics.json`](file:///home/vaseem/PROJECT_DL/reports/detection_metrics.json)*
- **Held-Out Test Set:** 644 defect crops across 269 unique physical steel strip images (NEU-DET).
- **YOLOv8 Detection:** $mAP_{50} = 0.6898$, Precision = $0.8002$, Recall = $0.5929$, Mean Latency = $5.65$ ms.
- **Multimodal Severity Regression:**
  - Continuous MAE: **$1.818$ points** (vs Feature-Only RF: $3.853$, Image-Only EfficientNet: $6.331$).
  - Continuous RMSE: **$2.411$ points** (vs RF: $4.668$, EfficientNet: $8.130$).
  - Coefficient of Determination ($R^2$): **$0.9840$** (vs RF: $0.9399$, EfficientNet: $0.8176$).
  - Pearson Correlation ($r$): **$0.9921$**, Spearman Correlation ($\rho$): **$0.9924$**.
- **Ordinal Severity Classification (4 Grades: Nominal, Low, Moderate, High/Critical):**
  - Ordinal Accuracy: **$92.39\%$** (vs RF: $94.10\%$, EfficientNet: $71.27\%$).
  - Quadratic Weighted Kappa ($\kappa$): **$0.9613$** (vs RF: $0.9694$, EfficientNet: $0.8330$).
  - Macro F1: **$0.9237$** (vs RF: $0.9393$, EfficientNet: $0.7350$).

### Task 02: Bayesian Epistemic Uncertainty & Split-Conformal Prediction
*Reference: [`TASK_02_UNCERTAINTY_AUDIT.md`](file:///home/vaseem/.gemini/antigravity-cli/brain/21d3fae6-93fc-4f4a-ad53-f53d7d55b542/TASK_02_UNCERTAINTY_AUDIT.md), [`reports/uncertainty/uncertainty_summary.json`](file:///home/vaseem/PROJECT_DL/reports/uncertainty/uncertainty_summary.json)*
- **Monte Carlo Dropout:** $N=25$ stochastic forward passes with frozen eval-mode BatchNorm.
- **Mean Epistemic Standard Deviation:** $\sigma = 1.323$ points (Median $\sigma = 1.341$).
- **Raw Gaussian Uncertainty Interval Coverage:** $72.98\%$ on held-out test split (under-covers due to non-Gaussian tails).
- **Split-Conformal Prediction Calibration:**
  - Calibration Set: 594 validation defects (completely isolated from test data).
  - Target Significance Level: $\alpha = 0.05$ (Nominal coverage: $95\%$).
  - Finite-Sample Quantile Multiplier: $q_{\hat{}} = 4.2938$ (derived from $\lceil (n+1)(1-\alpha) \rceil / n$).
  - **Held-Out Test Coverage:** **$95.96\%$** ($618$ of $644$ defects covered, binomial $95\%$ Wilson CI: $[94.18\%, 97.23\%]$).
  - Mean Conformal Interval Width: **$23.95$ severity points**.
- **Platt Temperature Scaling:** Reduces Expected Calibration Error (ECE) from **$36.88\%$** to **$7.75\%$** ($T = 3.995$).
- **Frozen QC Triage Thresholds:** `max_mc_std=2.0`, `max_conformal_width=18.0`, `critical_severity_threshold=62.0`.

### Task 03: Robustness Evaluation & Feature-Group Ablation
*Reference: [`TASK_03_ROBUSTNESS_ABLATION_REPORT.md`](file:///home/vaseem/.gemini/antigravity-cli/brain/21d3fae6-93fc-4f4a-ad53-f53d7d55b542/TASK_03_ROBUSTNESS_ABLATION_REPORT.md), [`reports/task03_robustness_ablation/task03_summary.json`](file:///home/vaseem/PROJECT_DL/reports/task03_robustness_ablation/task03_summary.json)*
- **Corruption Matrix:** 21 distinct experimental conditions evaluated (Clean baseline + 4 severity levels across Gaussian noise, Gaussian blur, multiplicative brightness, additive brightness, and contrast).
- **Clean Baseline MAE:** $1.818$ points.
- **Degradation Profiles:**
  - Severe Gaussian Noise (Level 4): MAE increases to $14.28$ points.
  - Severe Gaussian Blur (Level 4): MAE increases to $9.42$ points.
  - Severe Contrast Reduction (Level 4): MAE increases to $8.15$ points.
- **Feature Ablation Study:** 10 discrete configurations evaluated. Tabular branch provides significant noise immunity; removing spatial geometry causes immediate degradation ($+2.84$ MAE).
- **Target-Decoupled Verification:** Verified that the multimodal model maintains ranking fidelity even when direct formula components are withheld.

### Task 04: Explainability Evaluation (Verified & Corrected)
*Reference: [`TASK_04_EXPLAINABILITY_REPORT.md`](file:///home/vaseem/.gemini/antigravity-cli/brain/21d3fae6-93fc-4f4a-ad53-f53d7d55b542/TASK_04_EXPLAINABILITY_REPORT.md), [`reports/task04_explainability/explainability_summary.json`](file:///home/vaseem/PROJECT_DL/reports/task04_explainability/explainability_summary.json)*
1. **Target Layer Selection:** Evaluated Stage 7 (`features[7]`, 1280-D, $7 \times 7$) vs Stage 6 (`features[6]`, 256-D, $7 \times 7$). Stage 7 primary selected due to direct gradient flow into visual projection and sharper activation localization ($0.0154 \pm 0.0315$ vs Stage 6: $0.0617 \pm 0.0321$).
2. **Pointing Game & Bounding Box Prior:** Overall Pointing Game accuracy is **$79.50\%$** vs geometric chance prior **$58.30\%$** ($+21.20\%$ delta). On informative crops ($<80\%$ bounding-box coverage), Pointing Game accuracy reaches **$80.07\%$** vs random prior $55.40\%$ ($+24.67\%$ delta). High-coverage crops ($>80\%$) flagged ($57$ defects, $8.85\%$).
3. **Occlusion Faithfulness (MoRF vs LeRF):** MoRF Area Under Perturbation Curve is **$2.741$ severity points**, compared to **$1.418$ points** under LeRF—confirming a sensitivity advantage ratio of **$1.933\times$** ($+93.3\%$). Random occlusion AUPC was measured at $2.573$ points.
4. **Cascading Parameter Randomization (Adebayo et al.):** Trained model $\rho = 1.000 \to$ Random Regression Head $\rho = -0.176 \to$ Random Fusion/Backbone $\rho = 0.000$. Tabular control randomization maintained $\rho = 0.852$, verifying visual-branch fidelity.
5. **Axiomatic Tabular Attribution (Integrated Gradients):** Evaluated with $m=100$ steps, achieving mean completeness error of **$0.00385$ points** (relative completeness error **$0.024\%$**). Direct target formula constituents account for $13.40\%$, while surrogate descriptors account for $86.60\%$.

### Task 05: LLM-Based Inspection Assistant
*Reference: [`TASK_05_LLM_ASSISTANT_REPORT.md`](file:///home/vaseem/.gemini/antigravity-cli/brain/21d3fae6-93fc-4f4a-ad53-f53d7d55b542/TASK_05_LLM_ASSISTANT_REPORT.md), [`src/assistant/`](file:///home/vaseem/PROJECT_DL/src/assistant/)*
- **Service Architecture:** DeepSeek-V3 REST client (`deepseek-chat`) with JSON mode, 30s timeout, exponential backoff retries, and token sanitization.
- **Fail-Safe Offline Mode:** Infallible local rule-based fallback ([`LocalRuleBasedClient`](file:///home/vaseem/PROJECT_DL/src/assistant/llm_client.py)) ensures zero pipeline crashes.
- **Safety Boundaries:** Strictly prohibits claiming unmeasured 3D physical crack depth, pit depth, steel plate thickness loss, fatigue life, or unproven root causes.
- **Scenario Validation:** 10/10 operational scenarios verified with 100% schema validity and exact numerical preservation.
- **Unit & Integration Suite:** 19/19 dedicated tests passing; 76/76 total repository tests passing in 17.84s.

---

## 4. Reproducibility Command Directory

To guarantee full experimental reproducibility, the exact execution commands are codified below:

```bash
# 1. Run Complete Automated Test Suite (76 Unit & Integration Tests)
pytest -v

# 2. Run Single-Image Multimodal Inference Pipeline
python scripts/run_pipeline.py \
    --input_path outputs/test_batch_input/single_defect_scratches.jpg \
    --severity_model_type multimodal

# 3. Run Batch Specimen Analysis & Generate Diagnostic PNGs
python scripts/batch_analysis.py \
    --input_dir outputs/test_batch_input \
    --output_dir outputs/batch_evaluation

# 4. Run Defect Assistant CLI for Structured Inspection JSON
python scripts/defect_assistant.py \
    --report outputs/test_interactive_output/single_defect_scratches/specimen_summary.json \
    --structured

# 5. Launch Web Inspection Dashboard & GUI Server
python scripts/run_inspection_gui.py --host 127.0.0.1 --port 8080

# 6. Re-Verify SHA-256 Manifest Integrity
python scripts/verify_manifest_integrity.py

# 7. Evaluate Uncertainty Quantification Pipeline (Task 02)
python scripts/evaluate_uncertainty.py

# 8. Evaluate Robustness & Feature Ablation (Task 03)
python scripts/evaluate_robustness_ablation.py

# 9. Evaluate Explainability & Multimodal Attribution (Task 04)
python scripts/evaluate_explainability.py
```

---

## 5. Discrepancy & Blocker Disclosures

- **Numerical Drift:** None detected ($0.000$ drift across all 644 test samples).
- **Missing Files:** Zero. All 52 target assets exist and match SHA-256 signatures.
- **Unresolved Task 04 Issues:** None. All 6 corrections are verified and locked.
- **Credential Leakage:** Zero. Credentials are read strictly from environment variables and never written to disk or logs.

---

## 5b. Addendum: External Validation on GC10-DET (post-freeze, not in the sealed manifest)

300 held-out GC10-DET images (30 per class, single-class), same scoring script for both detectors
(class-agnostic box matching). Details: `reports/external_gc10/README.md`, `reports/external_gc10_finetuned/README.md`.

| Metric | Frozen NEU-DET detector | GC10 fine-tuned detector |
| :--- | ---: | ---: |
| Images with >=1 detection | 48.3% | 92.0% |
| GT box recall @ IoU 0.5 | 8.7% | 63.7% |
| Predicted-box precision @ IoU 0.3 | 21.0% | 65.9% |
| Total defects detected (batch run) | 252 | 431 |
| Specimens flagged for human triage | 132 / 300 | 195 / 300 |
| Fine-tuned native mAP@0.5 / 0.5:0.95 | n/a | 0.647 / 0.339 |

- The extra detections from the fine-tuned model are largely real (precision rose from 21% to 66%), so the
  higher count is not just noise. Specimen-level triage rose (44% -> 65%) because more defects are found;
  per-detection triage fell (91% -> 71%).
- Weakest classes after fine-tuning: rolled_pit (AP50 0.22), crease (0.33), inclusion (0.39); limited by
  training data (14-16 images for rolled_pit/crease). A v2 oversampling run did not improve on v1 and was not adopted.
- Severity, conformal and triage models were not retrained on GC10; severity is saturated on 2048x1000 images
  (needs scale normalisation) and is descriptive only.
- `models/detector_yolo_gc10.pt` is an addendum artifact; `configs/final_manifest.json` was not regenerated.

---

## 6. Certification

The research freeze is officially certified complete. All 52 assets listed in [`configs/final_manifest.json`](file:///home/vaseem/PROJECT_DL/configs/final_manifest.json) are sealed. The codebase is fully prepared for Stage 3 (End-to-End System Integration).
