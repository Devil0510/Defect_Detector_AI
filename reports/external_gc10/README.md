# External Validation on GC10-DET (Out-of-Distribution)

**Date:** 2026-11-27
**Models:** frozen NEU-DET models (`models/detector_yolo.pt` + multimodal severity), no retraining
**Data:** 300 images (30 per class, single-class images, seed 42) sampled from the public
**GC10-DET** dataset — X. Lv, F. Duan, J. Jiang, X. Fu, L. Gan, *"Deep Metallic Surface Defect
Detection: The New Benchmark and Detection Network,"* Sensors 20(6):1562, 2020. Obtained via the
Hugging Face mirror `lzhzj/gc10-det` (Roboflow export), licensed **CC BY 4.0**. None of these
images were used for training. Selection list: `data/raw/GC10-DET/selection.csv`.

**Reproduce:**
```bash
python3 scripts/batch_analysis.py -i data/raw/GC10-DET/images -o outputs/gc10_external_test -y --no_plots
python3 scripts/evaluate_external_gc10.py
```

## Why this is a hard test
- GC10-DET has 10 defect types; only **inclusion** (→ NEU `inclusion`) and roughly **rolled pit**
  (→ NEU `pitted_surface`) exist in NEU-DET. Detection is therefore scored class-agnostically.
- Images are 2048×1000 line-scan captures vs NEU-DET's 200×200 crops (different camera, scale, line).

## Results
| Metric (class-agnostic) | Value |
| :--- | ---: |
| Images with ≥1 detection | 48.3% |
| GT box recall @ IoU 0.3 | 12.8% |
| GT box recall @ IoU 0.5 | 8.7% |
| Predicted-box precision @ IoU 0.3 | 21.0% |
| Detections flagged for human review | 91.0% |
| Median detector confidence | 0.36 |

- Best: **crescent gap** (100% images detected, 51.6% box recall @0.5). Worst: **crease, welding line,
  waist folding** (0% box recall), **punching hole** (10% images detected).
- Overlapping classes: GC10 *inclusion* images received an NEU `inclusion` prediction 36.7% of the time
  (85% of boxes predicted on those images were `inclusion`); GC10 *rolled pit* was never predicted as
  `pitted_surface` (0%).

Full tables: `per_class_summary.csv`, `per_image_results.csv`, `gc10_to_neu_prediction_share_pct.csv`,
`external_gc10_summary.json`.

## Severity on GC10 is not meaningful
The EGSI formula normalises area by 4,000 px² and length by 200 px (NEU-DET's 200×200 scale). On
2048×1000 images the area term is saturated for **98.8%** of detections and the length term for
**96.4%**, so 99.6% of GC10 detections are graded High or Critical regardless of the defect. Severity
needs scale normalisation (e.g. relative to image size or physical mm/px calibration) before it can
transfer across datasets.

## Takeaways
1. The NEU-DET detector does not generalise to GC10-DET: most defects are missed or mislocalised.
2. The QC triage layer behaves sensibly out of distribution — it flags 91% of detections for human review.
3. Severity scoring is tied to NEU-DET image scale and must be normalised before cross-dataset use.
