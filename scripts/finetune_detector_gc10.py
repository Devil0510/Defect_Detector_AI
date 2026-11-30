"""
Fine-tune the NEU-DET YOLO detector on GC10-DET (10 classes).

Starts from the frozen NEU-DET weights (models/detector_yolo.pt) for transfer
learning; the 6-class head is re-initialised for GC10's 10 classes. The frozen
NEU-DET detector is never modified: the result is written to a NEW file.

Splits (configs/gc10_yolo_dataset.yaml, built from data/raw/GC10-DET):
    test  = the same 300 images used for the zero-shot external test (30/class)
    train/val = remaining 1,994 images, 85/15 random split (seed 42)

Usage:
    python3 scripts/finetune_detector_gc10.py --epochs 50
    python3 scripts/finetune_detector_gc10.py --epochs 1 --name timing_test   # quick timing run
"""
import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/detector_yolo.pt", help="Starting weights (NEU-DET detector)")
    ap.add_argument("--data", default="configs/gc10_yolo_dataset.yaml")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", default="gc10_finetune")
    ap.add_argument("--output_model", default="models/detector_yolo_gc10.pt")
    ap.add_argument("--metrics_out", default="reports/external_gc10/finetuned_detection_metrics.json")
    args = ap.parse_args()

    model = YOLO(str(ROOT / args.weights))
    model.train(
        data=str(ROOT / args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=args.device,
        workers=args.workers,
        seed=42,
        deterministic=True,
        project=str(ROOT / "runs" / "gc10"),
        name=args.name,
        exist_ok=True,
        plots=False,
        verbose=False,
    )

    best = ROOT / "runs" / "gc10" / args.name / "weights" / "best.pt"
    if args.name == "timing_test":
        print(f"Timing run finished; weights at {best} (not copied to models/).")
        return

    out_model = ROOT / args.output_model
    shutil.copy(best, out_model)
    print(f"Saved fine-tuned detector to {out_model}")

    # Evaluate on the held-out 300-image GC10 test split
    res = YOLO(str(out_model)).val(
        data=str(ROOT / args.data), split="test", imgsz=args.imgsz, batch=args.batch,
        device=args.device, plots=False, verbose=False,
        project=str(ROOT / "runs" / "gc10"), name=args.name + "_test", exist_ok=True,
    )
    names = res.names
    metrics = {
        "model": args.output_model,
        "init_weights": args.weights,
        "dataset": "GC10-DET (HF mirror lzhzj/gc10-det, CC BY 4.0); test = 300 held-out images",
        "epochs_requested": args.epochs,
        "imgsz": args.imgsz,
        "mAP_0.5": float(res.box.map50),
        "mAP_0.5_0.95": float(res.box.map),
        "precision": float(res.box.mp),
        "recall": float(res.box.mr),
        "per_class_ap50": {names[int(c)]: float(a) for c, a in zip(res.box.ap_class_index, res.box.ap50)},
        "per_class_ap50_95": {names[int(c)]: float(res.box.maps[int(c)]) for c in res.box.ap_class_index},
    }
    mp = ROOT / args.metrics_out
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
