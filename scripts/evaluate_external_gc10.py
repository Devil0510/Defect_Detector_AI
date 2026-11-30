"""
External validation on GC10-DET (out-of-distribution test).

Compares batch_analysis.py predictions on GC10-DET images against GC10-DET
ground-truth boxes. The detector was trained on NEU-DET (6 classes), and most
GC10 classes have no NEU counterpart, so detection is scored class-agnostically.
Class agreement is only checked for the two overlapping classes:
    GC10 inclusion  -> NEU inclusion
    GC10 rolled_pit -> NEU pitted_surface
There is no severity ground truth for GC10, so severity / QC triage outputs are
reported descriptively per GC10 class.

Usage:
    python3 scripts/evaluate_external_gc10.py \
        --selection data/raw/GC10-DET/selection.csv \
        --predictions outputs/gc10_external_test/MASTER_SUMMARY.csv \
        --output reports/external_gc10/
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CLASS_MAP = {"inclusion": "inclusion", "rolled_pit": "pitted_surface"}
NO_DEFECT = {"Clean_Surface", "", "nan", "None"}


def iou_xyxy(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def greedy_match(gts, preds, thr):
    """Return (#gt matched, #pred matched) with one-to-one greedy IoU matching."""
    pairs = sorted(
        ((iou_xyxy(g, p), gi, pi) for gi, g in enumerate(gts) for pi, p in enumerate(preds)),
        reverse=True,
    )
    used_g, used_p = set(), set()
    for iou, gi, pi in pairs:
        if iou < thr:
            break
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
    return len(used_g), len(used_p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selection", default="data/raw/GC10-DET/selection.csv")
    ap.add_argument("--predictions", default="outputs/gc10_external_test/MASTER_SUMMARY.csv")
    ap.add_argument("--output", default="reports/external_gc10")
    args = ap.parse_args()

    sel = pd.read_csv(args.selection)
    pred = pd.read_csv(args.predictions)
    # Normalize column names across run_pipeline.py and batch_analysis.py outputs
    pred = pred.rename(columns={
        "original_filename": "image_name",
        "predicted_class": "defect_class",
        "human_triage_required": "requires_human_triage",
    })
    if "neural_severity_mean" in pred.columns:
        pred["severity_score"] = pred["neural_severity_mean"]
    name_col = "image_name"
    pred["is_defect"] = ~pred["defect_class"].astype(str).isin(NO_DEFECT)

    per_image = []
    for _, r in sel.iterrows():
        gts = [[x, y, x + w, y + h] for x, y, w, h, _c in json.loads(r["boxes_xywh_json"])]
        p = pred[(pred[name_col] == r["local_name"]) & pred["is_defect"]]
        pboxes = p[["bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax"]].astype(float).values.tolist()
        g30, p30 = greedy_match(gts, pboxes, 0.3)
        g50, p50 = greedy_match(gts, pboxes, 0.5)
        mapped = CLASS_MAP.get(r["gc10_class_en"])
        per_image.append({
            "image": r["local_name"],
            "gc10_class": r["gc10_class_en"],
            "n_gt": len(gts),
            "n_pred": len(pboxes),
            "detected_any": len(pboxes) > 0,
            "gt_hit_iou30": g30, "pred_hit_iou30": p30,
            "gt_hit_iou50": g50, "pred_hit_iou50": p50,
            "pred_classes": ";".join(sorted(set(p["defect_class"]))),
            "mapped_neu_class": mapped or "",
            "mapped_class_predicted": bool(mapped and mapped in set(p["defect_class"])),
            "mean_severity": float(p["severity_score"].mean()) if len(p) else np.nan,
            "any_triage": bool(p["requires_human_triage"].astype(str).str.lower().eq("true").any()) if len(p) else False,
        })
    df = pd.DataFrame(per_image)

    def summarize(g):
        return pd.Series({
            "images": len(g),
            "image_detection_rate_pct": 100 * g["detected_any"].mean(),
            "box_recall_iou30_pct": 100 * g["gt_hit_iou30"].sum() / max(1, g["n_gt"].sum()),
            "box_recall_iou50_pct": 100 * g["gt_hit_iou50"].sum() / max(1, g["n_gt"].sum()),
            "box_precision_iou30_pct": 100 * g["pred_hit_iou30"].sum() / max(1, g["n_pred"].sum()),
            "preds_per_image": g["n_pred"].mean(),
            "mean_severity": g["mean_severity"].mean(),
            "triage_rate_pct_of_detected": 100 * g.loc[g["detected_any"], "any_triage"].mean() if g["detected_any"].any() else np.nan,
        })

    per_class = df.groupby("gc10_class").apply(summarize, include_groups=False).round(2)
    overall = summarize(df).round(2)

    # NEU class predicted for each GC10 class (share of predicted boxes)
    merged = pred[pred["is_defect"]].merge(sel[["local_name", "gc10_class_en"]], left_on=name_col, right_on="local_name")
    confusion = pd.crosstab(merged["gc10_class_en"], merged["defect_class"], normalize="index").mul(100).round(1)

    mapped = {
        k: {"images": int((df["gc10_class"] == k).sum()),
            "neu_class": v,
            "mapped_class_predicted_pct": round(100 * df.loc[df["gc10_class"] == k, "mapped_class_predicted"].mean(), 2)}
        for k, v in CLASS_MAP.items()
    }

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_image_results.csv", index=False)
    per_class.to_csv(out / "per_class_summary.csv")
    confusion.to_csv(out / "gc10_to_neu_prediction_share_pct.csv")
    summary = {
        "dataset": "GC10-DET (Hugging Face mirror lzhzj/gc10-det, CC BY 4.0)",
        "images_evaluated": int(len(df)),
        "selection": "30 images per GC10 class, single-class images, seed 42",
        "overall": overall.to_dict(),
        "overlapping_class_agreement": mapped,
        "per_class": per_class.to_dict(orient="index"),
    }
    (out / "external_gc10_summary.json").write_text(json.dumps(summary, indent=2))

    pd.set_option("display.width", 200)
    print("OVERALL"); print(overall.to_string())
    print("\nPER GC10 CLASS"); print(per_class.to_string())
    print("\nOVERLAPPING CLASSES"); print(json.dumps(mapped, indent=1))
    print("\nNEU CLASS PREDICTED (% of predicted boxes) PER GC10 CLASS"); print(confusion.to_string())
    print(f"\nSaved to {out.resolve()}")


if __name__ == "__main__":
    main()
