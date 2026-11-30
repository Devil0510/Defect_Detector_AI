# FINAL ARTIFACT INTEGRITY & VERIFICATION REPORT

**Project:** AI-Based Steel Surface Defect Severity Assessment  
**Milestone:** Task 06 — Final System Integration, Validation & Project Completion  
**Audit Timestamp (UTC):** 2026-11-27T12:54:10.515653+00:00  
**Audit Status:** **100% BYTE-FOR-BYTE INTEGRITY VERIFIED**  

---

## 1. Verification Summary

- **Total Target Assets Verified:** `52` of `52`
- **Checksum Mismatches:** `0`
- **Hashing Algorithm:** Cryptographic SHA-256 (64-character hexadecimal)
- **Reference Manifest:** [`configs/final_manifest.json`](../configs/final_manifest.json)

```mermaid
flowchart LR
    Manifest["Manifest Assets (52)"] --> Verifier["Independent SHA-256 Recompute"]
    Verifier --> Pass["100% Intact (52)"]
    Verifier --> Fail["Failures (0)"]
```

---

## 2. Verified Asset Inventory by Category

### Category: `models_and_checkpoints`

| Relative Path | Size (Bytes) | SHA-256 Checksum (Full) | Status |
| :--- | :---: | :--- | :---: |
| `models/detector_yolo.pt` | 6,199,018 | `5f2269a1b274063d6748cdfd42058415acfa1220901dfd5c087053d94916d40b` | **PASS** |
| `models/multimodal_severity_model.pt` | 83,525,099 | `e39e2187c41568cab54e34e7c9a4625c48bc9e6f0336a24de91a674cadb82146` | **PASS** |
| `models/multimodal_feature_scaler.json` | 4,273 | `0ff87c5cd63c91174ea0309093c55414c358e04c0fda01c8d098c39063f4d856` | **PASS** |
| `models/multimodal_conformal_calibrator.json` | 147 | `0c15ebfe5a6c54a910159c479b680d357ae12dbfa7c818b470e26685118a5063` | **PASS** |
| `models/multimodal_temperature_scaler.json` | 64 | `c51b4d5d0c17bd8c435254fb788e69476ed4f2ac9dfcc79c81bdc09e506ad308` | **PASS** |
| `models/severity_rf.pkl` | 2,998,810 | `82509d372f3d415aeea75f93fbdbf041fe030fb239d76f364744dea9ff8472df` | **PASS** |
| `models/severity_efficientnet_v2.pt` | 82,930,227 | `4901c53ad29bd93d368f341aa78581b9dcf3f6ce9bce30e580f689c96bcc7b2e` | **PASS** |
| `models/detector_yolo11m.pt` | 40,470,572 | `d2a1d115a1a22c150d92658418051e5ca63c91111da1c1f1b8cb6ff2176bf06c` | **PASS** |
| `models/conformal_calibrator.json` | 109 | `f1739e153325b9ebee99266f565a789e402f70051f10f6248c6b5fdb537d77c6` | **PASS** |
| `models/temperature_scaler.json` | 63 | `bb6d8231f4b8cfe9ddd022eae466c6715b39146277628c2ea9ee5c9f9ab520c4` | **PASS** |
| `models/multimodal_config.json` | 1,373 | `26b5ec614b114e978a66c68ee22cc8bce9567e69c65092f81171511a4ae6c397` | **PASS** |


### Category: `configurations`

| Relative Path | Size (Bytes) | SHA-256 Checksum (Full) | Status |
| :--- | :---: | :--- | :---: |
| `configs/dataset.yaml` | 463 | `e5df0388e685ec517f437f44edd6aa0ba6dd61b75322648a804f5802fd7be923` | **PASS** |
| `configs/yolo_dataset.yaml` | 213 | `4add32c27eb6c10426801df9853d8357ab916c466188d2ea69a2cf83563cf469` | **PASS** |
| `configs/qc_triage_config.json` | 1,403 | `94bdae4fb6bddc912e462bb79f5f37d0a752540a183703d2139ce1e74ec1199a` | **PASS** |
| `configs/explainability_config.json` | 1,724 | `ba3eb0c17e629b9de47093960b3fcdefde6a77b4e2203933a9846c9574b7ecf0` | **PASS** |
| `configs/robustness_ablation_config.json` | 5,282 | `47cc38d6d46497ae2724d39a333e07bd8018b97db54530cca142f1d35cd24abf` | **PASS** |
| `configs/deepseek_config.example.json` | 335 | `802e3b597b71fe45d21b033dee6608df34acbadfd2d5604e41eb5fee69d6848c` | **PASS** |


### Category: `dataset_splits`

| Relative Path | Size (Bytes) | SHA-256 Checksum (Full) | Status |
| :--- | :---: | :--- | :---: |
| `data/splits/train.txt` | 23,258 | `b73a101a8e55562b7b77031c7ef4d8399bf959c47f6f3ec2c0609da6e689fb30` | **PASS** |
| `data/splits/val.txt` | 4,957 | `e8bd27c6806ef2af9877274841ae527ae5bbab3d08c4fca363fc97d5ed0b7a35` | **PASS** |
| `data/splits/test.txt` | 5,064 | `b4d92708937325001b1fc62584733fa68c79bc7a6b3aef8bd61e2e2e2fd5a4a5` | **PASS** |
| `data/splits/train_yolo.txt` | 82,634 | `7b2d0b6bb4cef9a74928986e4c11b73cb7999f49265f7f4c0bf20d09d8d878a8` | **PASS** |
| `data/splits/val_yolo.txt` | 17,629 | `980397cc59d9bc0fb4c414da2efea6819ff8014ab784292f5360009f95d949be` | **PASS** |
| `data/splits/test_yolo.txt` | 17,976 | `a56f2cd015444c1568313c3cd1d8b7fcdfc20ee5611be5e4854b4f0cd263aab0` | **PASS** |


### Category: `experimental_metrics_and_csvs`

| Relative Path | Size (Bytes) | SHA-256 Checksum (Full) | Status |
| :--- | :---: | :--- | :---: |
| `reports/multimodal_comparison_metrics.json` | 2,198 | `1bfc5cbcc4f9a8433acb4876c1c0845d741f303d83dd94056905357c17f32b3c` | **PASS** |
| `reports/neural_severity_metrics.json` | 781 | `b52ca0578f6ca1fd1c8c3760ca8eb13088c08cc6ac0d5c0525c0b97e4f17f521` | **PASS** |
| `reports/severity_metrics.json` | 714 | `9add61050ef803c0059525c186c7c13fb23d089cf2e484ac36cabc5284a907d0` | **PASS** |
| `reports/detection_metrics.json` | 678 | `f7cadcabc18dff397843a81c2816b4fbd3f42fcc7a363c24e8ef0868ec840f1c` | **PASS** |
| `reports/task03_robustness_ablation/task03_summary.json` | 922 | `df9ab47a25162835391c20565fb88661a406559af4d3f49cf6b309f9e287a408` | **PASS** |
| `reports/task03_robustness_ablation/robustness_results.csv` | 11,633 | `eb7112adb763ad948c140ec3f56c511f06432caee77a3ec2ba95979f7cecaa23` | **PASS** |
| `reports/task03_robustness_ablation/ablation_results.csv` | 2,286 | `7d43de4f25d1b03b371f1238f57f0648ec8a043d6384dda93c9aaafe5e608d3a` | **PASS** |
| `reports/uncertainty/uncertainty_summary.json` | 3,870 | `d312f03714e3dd4263bcf43f6ee0d86c0e987e08057fbdeef4c220b45b42ffe4` | **PASS** |
| `reports/uncertainty/conformal_evaluation.json` | 4,728 | `44a926426504bc5f73560489a7e8e2ec420b19c41072b9a529beddea21b904fd` | **PASS** |
| `reports/uncertainty/qc_triage_evaluation.json` | 4,864 | `6afcc09aaa7214d07ca87a172c8d81b69312afb83cf7f7f1ea81f96cb38699c7` | **PASS** |
| `reports/task04_explainability/explainability_summary.json` | 1,886 | `8d3ffaa7632993a92177fd5c0d9e518fa697ae3d9a6f50422a448b8a46d6878f` | **PASS** |
| `reports/task04_explainability/per_defect_explanations.csv` | 201,356 | `75f5d7b4b412967da56c1ff4da0cf56f0bd94f7865afa7ac03e3cfacc12df38f` | **PASS** |
| `reports/task04_explainability/localization_analysis/localization_metrics.csv` | 163,946 | `aa90e7b18425b46160dbce847bd759a977781487ed4fada09f131e1022d87a57` | **PASS** |
| `reports/task04_explainability/occlusion_analysis/occlusion_results.csv` | 26,613 | `9957d34dc8dd3ac0a63165f12d218673cc5af8c1a6b282b8db1028d384e09d3a` | **PASS** |
| `reports/task04_explainability/randomization_analysis/randomization_results.csv` | 11,575 | `40555343ddf6990032835d1d7b800937ca347242940979736adf31b1f0ecf9bc` | **PASS** |
| `reports/task04_explainability/integrated_gradients/feature_group_attributions.csv` | 136,672 | `ba140395140dfee900bd989c0b5ceeddb9993fdae0d6916f55edabfaf62c54b1` | **PASS** |
| `reports/task04_explainability/integrated_gradients/tabular_feature_attribution_summary.csv` | 1,724 | `b4cc4cc1a06f9ca2731d55f83d8acd079bacad9d57234c8337cdf2483967c92f` | **PASS** |


### Category: `publication_figures_and_bundles`

| Relative Path | Size (Bytes) | SHA-256 Checksum (Full) | Status |
| :--- | :---: | :--- | :---: |
| `reports/task04_explainability/figures/figure_01_stage6_vs_stage7_comparison.png` | 1,554,672 | `e3ad87b23819eb95a09819e2499747cdd8ab8448bfeffa5c2934ab52250afdda` | **PASS** |
| `reports/task04_explainability/figures/figure_02_coordinate_mapping_and_padding.png` | 595,577 | `5308d30aeb5cbf619cb1ccd1213be96d0fec7cb10e53c64a1666d3f74e6e274c` | **PASS** |
| `reports/task04_explainability/figures/figure_03_box_coverage_and_pointing_game.png` | 430,407 | `3b264a6aa6ded375487a17e87b1863a7fafecd317e197b4e48a3935d19bc51f3` | **PASS** |
| `reports/task04_explainability/figures/figure_04_cascading_parameter_randomization.png` | 878,339 | `e9c73d3314030e7a302f1d4817fd7ce338c00330a27f07b4b87acdbdb75e5ac7` | **PASS** |
| `reports/task04_explainability/figures/figure_05_morf_lerf_occlusion_curves.png` | 470,782 | `c9e1023999df5c7e5d44bd7e02817b8746a9031f42536478bf1c18866d1d4e1a` | **PASS** |
| `reports/task04_explainability/figures/figure_06_tabular_integrated_gradients_top_features.png` | 259,577 | `4165d88dabb4034ef69ed77095a893adeec94d12ca6f47cb6bc3794b63d19871` | **PASS** |
| `reports/task04_explainability/figures/figure_07_feature_group_attribution_by_category.png` | 194,156 | `e554862d11b24a6048eff44249c8c15766a6716b1cdc3564942cf95eb81d7b74` | **PASS** |
| `reports/task04_explainability/figures/figure_08_uncertainty_explanation_contrast.png` | 720,699 | `ba867f0dbd4f936a550d45c17b5f43be23e2b0c3c7ffc16c19b2ed8700f72381` | **PASS** |
| `reports/task04_explainability/figures/figure_09_correct_vs_incorrect_diagnostics.png` | 661,717 | `c8aaa285656689705a0dad8107108158cc8476d625f8f657fda49f40584b2fcd` | **PASS** |
| `reports/task04_explainability/figures/figure_10_target_formula_vs_surrogate_attribution.png` | 194,610 | `96210eb1589579fce9b560f6b215e16a56d75f81d407fdbeea9f9314b6058383` | **PASS** |
| `reports/task04_explainability/figures/figure_11_multimodal_case_studies_gallery.png` | 9,146,083 | `92474581681d7e6faf38b1fd94ecfbb903e3c7208a03eacab486d315ade12ecf` | **PASS** |
| `reports/task04_explainability/task04_review_bundle.zip` | 14,478,590 | `ea187d8ab29f18f60bf95fd3e8336c21560cabc0d6f59f6dd785004cf939e5af` | **PASS** |


---

## 3. Discrepancy & Violation Disclosures

Zero discrepancies detected. None of the frozen model weights, calibration matrices, split lists, or experimental metrics have been modified or overwritten.

---

## 4. Verification Certification

All `52` protected research artifacts have been independently computed and matched against `configs/final_manifest.json`.
The research freeze is certified stable, immutable, and reproducible.
