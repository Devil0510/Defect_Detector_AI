# GC10-DET: frozen NEU-DET detector vs. GC10 fine-tuned detector

**Date:** 2026-11-27
**Same 300 held-out GC10 test images, same scoring script** (`scripts/evaluate_external_gc10.py`, class-agnostic
box matching) for both rows. Test images were excluded from fine-tuning (train/val = remaining 1,994 images, 85/15, seed 42).

| Metric (class-agnostic) | Frozen NEU-DET (`detector_yolo.pt`) | GC10 fine-tuned (`detector_yolo_gc10.pt`) |
| :--- | ---: | ---: |
| Images with >=1 detection | 48.3% | 92.0% |
| GT box recall @ IoU 0.3 | 12.8% | 68.8% |
| GT box recall @ IoU 0.5 | 8.7% | 63.7% |
| Predicted-box precision @ IoU 0.3 | 21.0% | 65.9% |
| Detections flagged for human review | 91.0% | 70.7% |

Native 10-class detection metrics on the same test split (Ultralytics val, `finetuned_detection_metrics.json`
in `../external_gc10/`): mAP@0.5 = 0.647, mAP@0.5:0.95 = 0.339, P = 0.616, R = 0.631.
Weakest classes (AP@0.5): rolled_pit 0.22, crease 0.33, inclusion 0.39.

## Caveats
- Fine-tuning started from the NEU-DET detector and re-initialised the head for 10 classes; the frozen
  NEU-DET weights are unchanged. Best epoch was chosen on the val split (mAP50 0.653); test mAP50 is 0.647.
- The "overlapping class agreement" block in `external_gc10_summary.json` still maps GC10 rolled_pit to the NEU
  class `pitted_surface`. The fine-tuned model emits GC10 class names, so that 0.0% is a scoring artifact,
  not a detection failure; ignore it for this model.
- The severity / conformal / QC-triage models were **not** retrained on GC10. Severity numbers here (and the triage
  rate) are descriptive only; there is no GC10 severity ground truth.
- Single-class images only, 30 per class: results do not cover multi-defect images.

## Artifact
`models/detector_yolo_gc10.pt`  SHA-256 `5a6bb2a539b4c029c6eee3dda7185d58f34eff720c396713bee35ff55bc9c55a`
(Recorded here as an addendum; the frozen manifest `configs/final_manifest.json` was not regenerated.)

Reproduce:
```bash
python3 scripts/batch_analysis.py -i data/raw/GC10-DET/images -o outputs/gc10_external_test_finetuned -y --no_plots --detector_weights models/detector_yolo_gc10.pt
python3 scripts/evaluate_external_gc10.py --predictions outputs/gc10_external_test_finetuned/MASTER_SUMMARY.csv --output reports/external_gc10_finetuned
```

## Experiment: v2 (rare-class oversampling, not adopted)
Same 300 held-out test images. v2 = rolled_pit/crease images repeated 5x, waist_folding/inclusion 2x in the
train list, imgsz 704 (800 ran out of memory on the 4 GB GPU), batch 8, 50 epochs
(`configs/gc10_yolo_dataset_v2.yaml`, `reports/external_gc10_v2/finetuned_detection_metrics.json`).

| Test metric | v1 (default) | v2 |
| :--- | ---: | ---: |
| mAP@0.5 | 0.647 | 0.646 |
| mAP@0.5:0.95 | 0.339 | 0.319 |
| Precision / Recall | 0.616 / 0.631 | 0.649 / 0.657 |
| AP50 rolled_pit | 0.221 | 0.240 |
| AP50 crease | 0.328 | 0.373 |
| AP50 inclusion | 0.390 | 0.351 |
| AP50 waist_folding | 0.851 | 0.799 |

**Conclusion:** no clear win. Rare-class AP moved by a few points either way, overall mAP50 is flat and
mAP50-95 is lower. With only 30 test images per class these differences are within noise, so v1 stays the
default. The weak classes are limited by data (14-16 training images for rolled_pit/crease), not by training
settings; more labelled examples are the real fix. v2 SHA-256: `197d5a4bff2baad6475894889479316e96fa8b9289bdedeeb5db165215e8b3c5`.

## Visual check (`visual_check.png`)
Two single-class test images per GC10 class, ground truth in green, predictions (conf >= 0.25) in red.
Observed failure modes: crease is often labelled welding_line or water_spot (and box positions drift);
rolled_pit is confused with inclusion/silk_spot; oil_spot is sometimes called silk_spot; tiny punching holes and
faint silk_spot can be missed; waist_folding produces duplicate overlapping boxes. Crescent gap, inclusion,
welding line and large waist-folding regions localise well. Cherry-picked sample is not claimed: first two files per class.
