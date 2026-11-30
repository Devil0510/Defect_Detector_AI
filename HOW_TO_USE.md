# How to Use the Steel Defect Pipeline

A short, practical guide: where to put your images, how to run the pipeline on them,
and where the JSON results go. For the science and training details, see `README.md`.

---

## 1. Folder layout (where things go)

```
PROJECT_DL/
├── data/inbox/                  <-- PUT YOUR IMAGES HERE (one sub-folder per batch)
│   └── 2026-11-30_line3/
│       ├── plate_001.jpg
│       └── plate_002.png
│
└── outputs/batches/             <-- RESULTS ARE SAVED HERE (one sub-folder per batch)
    └── 2026-11-30_line3/
        ├── BATCH_METADATA.json          run info (models used, counts, timings)
        ├── MASTER_SUMMARY.csv           one row per detected defect, all images
        ├── SPECIMEN_SUMMARY.csv         one row per image
        ├── PROCESSING_ERRORS.csv        only if some images failed
        ├── plate_001/
        │   ├── specimen_summary.json    <-- per-image JSON result
        │   ├── specimen_summary.csv
        │   └── diagnostics/             per-defect diagnostic PNGs (unless --no_plots)
        └── plate_002/
            └── ...
```

Both `data/inbox/` and `outputs/batches/` are git-ignored, so images and results are never
committed by accident.

**Naming tip:** name each batch folder `YYYY-MM-DD_<source>` (e.g. `2026-11-30_line3`), and
use the **same name** for the input and output folder. Then you always know which results
came from which images.

---

## 2. Upload the images

Supported formats: `.jpg .jpeg .png .bmp .tif .tiff` (hidden files and other files are skipped).

**On this machine**
```bash
mkdir -p ~/PROJECT_DL/data/inbox/2026-11-30_line3
cp /path/to/your/images/*.jpg ~/PROJECT_DL/data/inbox/2026-11-30_line3/
```

**From another computer (laptop → this workstation)**
```bash
scp -r ./my_images  vaseem@<workstation-ip>:~/PROJECT_DL/data/inbox/2026-11-30_line3
```
(or use any file manager / USB stick and copy into `data/inbox/<batch>/`.)

Images in sub-folders are only picked up if you add `-r` (recursive) when running.

---

## 3. Run the pipeline on the folder

Always run from the project folder, with the **system `python3`** (it has PyTorch + CUDA;
the `.venv` does not):

```bash
cd ~/PROJECT_DL
python3 scripts/batch_analysis.py \
    -i data/inbox/2026-11-30_line3 \
    -o outputs/batches/2026-11-30_line3 \
    -y
```

| Option | What it does |
| :--- | :--- |
| `-i <folder>` | input image folder |
| `-o <folder>` | output folder (created if missing) |
| `-y` | don't ask "Proceed? [Y/N]" |
| `-r` | also scan sub-folders |
| `--no_plots` | skip diagnostic PNGs (~24 KB per image saved; numbers unchanged) |
| `--device cuda` / `cpu` | force GPU or CPU (default: auto) |
| `--conf_threshold 0.20` | detector confidence cut-off (lower = more detections) |
| `--detector_weights <file.pt>` | choose the detector (see below) |

**Interactive mode:** run `python3 scripts/batch_analysis.py` with no `-i/-o` and it will
ask for the input and output folders.

### Which detector?

| Your images look like… | Use | Classes |
| :--- | :--- | :--- |
| NEU-DET style 200×200 crops (default) | *(nothing — default is `models/detector_yolo11m.pt`)* | crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches |
| GC10-DET style 2048×1000 line-scan images | `--detector_weights models/detector_yolo_gc10.pt` | punching_hole, welding_line, crescent_gap, water_spot, oil_spot, silk_spot, inclusion, rolled_pit, crease, waist_folding |

> **Severity caveat:** the severity score was calibrated on NEU-DET's 200×200 scale. On large
> images (e.g. GC10's 2048×1000) the area/length terms saturate and almost every defect is
> graded High/Critical. Treat severity on such images as not meaningful; the detection boxes
> and classes are still valid.

### Example output in the terminal
```
BATCH PROCESSING COMPLETE
Images discovered        : 300
Successfully processed   : 300
Total defects detected   : 431
Human triage recommended : 195 specimen(s)
Batch Metadata JSON      : .../outputs/batches/2026-11-30_line3/BATCH_METADATA.json
```

---

## 4. The JSON output

### Per image: `outputs/batches/<batch>/<image_name>/specimen_summary.json`
```json
{
  "specimen_id": "plate_001",
  "original_filename": "plate_001.jpg",
  "processing_status": "SUCCESS",
  "total_defects_detected": 1,
  "requires_human_inspection": true,
  "defects": [
    {
      "defect_id": 1,
      "predicted_class": "scratches",
      "detector_confidence": 0.82,
      "bounding_box": [x_min, y_min, x_max, y_max],
      "defect_area_px": 1800.0,
      "geometric_severity": 47.7,
      "geometric_severity_grade": "High",
      "neural_severity_mean": 45.1,
      "neural_severity_std": 1.1,
      "conformal_interval_lower": 40.3,
      "conformal_interval_upper": 49.9,
      "qc_status": "HUMAN_REVIEW_REQUIRED",
      "human_triage_required": true
    }
  ]
}
```

| Field | Meaning |
| :--- | :--- |
| `predicted_class`, `detector_confidence` | defect type and YOLO confidence (0–1) |
| `bounding_box` | pixel coordinates `[x_min, y_min, x_max, y_max]` |
| `neural_severity_mean` | severity score 0–100 (model prediction) |
| `neural_severity_grade` | Low / Medium / High / Critical (thresholds 25 / 45 / 62) |
| `conformal_interval_lower/upper` | 95% range for the severity score |
| `qc_status`, `human_triage_required` | whether a person should check this defect |

An image with no defects has `"total_defects_detected": 0` and an empty `defects` list.

### Per batch: `outputs/batches/<batch>/BATCH_METADATA.json`
Counts, timing, device, and the exact model files used — keep it with the results for
traceability.

### Want everything in ONE JSON file?
```bash
python3 - <<'EOF'
import json, glob, sys
batch = "outputs/batches/2026-11-30_line3"        # <-- change this
items = [json.load(open(p)) for p in sorted(glob.glob(f"{batch}/*/specimen_summary.json"))]
json.dump({"metadata": json.load(open(f"{batch}/BATCH_METADATA.json")), "specimens": items},
          open(f"{batch}/ALL_RESULTS.json", "w"), indent=2)
print(f"wrote {batch}/ALL_RESULTS.json with {len(items)} images")
EOF
```

### Where to keep results long-term
- Keep them in `outputs/batches/<batch>/` (big disk: `/mnt/data`, ~180 GB free).
- To hand results to someone, zip the batch folder:
  `cd outputs/batches && zip -r 2026-11-30_line3.zip 2026-11-30_line3`
- Don't save results in your home folder outside the project; the root disk is almost full.

---

## 5. Alternatives

**Single image**
```bash
python3 scripts/run_pipeline.py --help      # shows the single-image options
```

**Web dashboard (upload in the browser)**
```bash
python3 scripts/run_inspection_gui.py --port 8080
# open http://127.0.0.1:8080
```
Uploaded images are stored in `outputs/user_uploads/`; JSON/PDF exports in `outputs/exports/`.

**Ask the assistant to explain a result**
```bash
python3 scripts/defect_assistant.py --help
```

---

## 6. Troubleshooting

| Problem | Fix |
| :--- | :--- |
| `No supported images found` | check the folder path and file extensions; add `-r` for sub-folders |
| `ModuleNotFoundError: torch` | you used the `.venv`; run with the system `python3` |
| `No space left on device` | use `--no_plots`, and keep outputs under `~/PROJECT_DL` (on `/mnt/data`) |
| `The current directory no longer exists` | run `cd ~ && cd ~/PROJECT_DL` and try again |
| Very slow | check the GPU is used: `python3 -c "import torch; print(torch.cuda.is_available())"` |
