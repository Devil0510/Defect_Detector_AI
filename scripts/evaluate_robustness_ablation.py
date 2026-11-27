#!/usr/bin/env python3
"""
Scientific Robustness Testing and Feature Ablation Study Pipeline.

TASK 03 — ROBUSTNESS & ABLATION
AI-Based Surface Defect Characterization

Validates:
1. Model robustness under 20 controlled synthetic image corruptions + 1 clean baseline:
   - Gaussian Noise (σ in {5, 10, 15, 25})
   - Gaussian Blur (σ in {0.5, 1.0, 1.5, 2.5})
   - Multiplicative Brightness (α in {0.8, 0.9, 1.1, 1.2})
   - Additive Brightness (δ in {-40, -20, +20, +40})
   - Contrast Variation (γ in {0.70, 0.85, 1.15, 1.30})
2. Multimodal input consistency: Recomputation of derived morphological/texture features
   from corrupted imagery before multimodal and feature-only inference.
3. Conformal prediction interval coverage and width under distribution shift
   using frozen validation calibrator (q_hat = 4.2938).
4. Severity robustness vs upstream detector localization robustness.
5. Systematic feature-group ablation (Leave-One-Group-Out & Single-Group-Only).
6. Target-decoupled model retraining (34 features withholding target formula constituents)
   across 3 deterministic random seeds (42, 123, 456).
7. Generates 8 publication-quality figures (300 DPI) and structured CSV/JSON deliverables.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple, List

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torchvision import transforms
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    cohen_kappa_score
)
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import get_logger
from src.segmentation.weak_segmenter import WeakROIThresholdSegmenter
from src.features.extractor import DefectFeatureExtractor
from src.severity.index_calculator import TransparentSeverityIndexCalculator
from src.severity.multimodal_fusion import (
    MultimodalSeverityFusionModel,
    FeatureStandardScaler,
    FEATURE_COLS_38,
    prepare_38d_feature_dataframe
)
from src.severity.neural_severity import EfficientNetV2SeverityModel
from src.severity.uncertainty import ConformalPredictionCalibrator

logger = get_logger("evaluate_robustness_ablation")

# Plot styling
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight"
})


# ─────────────────────────────────────────────────────────────────────────────
# 1. Synthetic Corruption Primitives (Deterministically Seeded)
# ─────────────────────────────────────────────────────────────────────────────

def apply_gaussian_noise(image: np.ndarray, sigma: float, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

def apply_gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    ksize = int(2 * round(3 * sigma) + 1)
    ksize = max(ksize, 3)
    if ksize % 2 == 0:
        ksize += 1
    return cv2.GaussianBlur(image, (ksize, ksize), sigma)

def apply_multiplicative_brightness(image: np.ndarray, alpha: float) -> np.ndarray:
    return np.clip(image.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

def apply_additive_brightness(image: np.ndarray, delta: int) -> np.ndarray:
    return np.clip(image.astype(np.int16) + delta, 0, 255).astype(np.uint8)

def apply_contrast_variation(image: np.ndarray, gamma: float) -> np.ndarray:
    mean_val = float(np.mean(image))
    return np.clip(mean_val + gamma * (image.astype(np.float32) - mean_val), 0, 255).astype(np.uint8)


def get_corrupted_image(image: np.ndarray, condition: Dict[str, Any], seed: int = 42) -> np.ndarray:
    family = condition.get("family", "none")
    param = condition.get("param", 0)

    if family == "gaussian_noise":
        return apply_gaussian_noise(image, float(param), seed=seed)
    elif family == "gaussian_blur":
        return apply_gaussian_blur(image, float(param))
    elif family == "multiplicative_brightness":
        return apply_multiplicative_brightness(image, float(param))
    elif family == "additive_brightness":
        return apply_additive_brightness(image, int(param))
    elif family == "contrast_variation":
        return apply_contrast_variation(image, float(param))
    else:
        return image.copy()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Evaluation Metrics Calculation Helper
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(
    y_true_s: np.ndarray,
    y_pred_s: np.ndarray,
    y_true_c: np.ndarray,
    y_pred_c: np.ndarray
) -> Dict[str, float]:
    y_pred_s = np.nan_to_num(y_pred_s, nan=50.0, posinf=100.0, neginf=0.0)
    y_pred_c = np.nan_to_num(y_pred_c, nan=0, posinf=3, neginf=0).astype(int)

    mae = float(mean_absolute_error(y_true_s, y_pred_s))
    rmse = float(np.sqrt(mean_squared_error(y_true_s, y_pred_s)))
    r2 = float(r2_score(y_true_s, y_pred_s))
    pr, _ = pearsonr(y_true_s, y_pred_s) if len(y_true_s) > 2 else (0.0, 1.0)
    sr, _ = spearmanr(y_true_s, y_pred_s) if len(y_true_s) > 2 else (0.0, 1.0)
    acc = float(accuracy_score(y_true_c, y_pred_c)) * 100.0
    f1 = float(f1_score(y_true_c, y_pred_c, average="macro", zero_division=0))
    qwk = float(cohen_kappa_score(y_true_c, y_pred_c, weights="quadratic"))

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "pearson_r": round(float(pr), 4),
        "spearman_rho": round(float(sr), 4),
        "accuracy_pct": round(acc, 2),
        "macro_f1": round(f1, 4),
        "qwk": round(qwk, 4)
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. Multimodal Feature Recomputation Engine
# ─────────────────────────────────────────────────────────────────────────────

def recompute_features_for_test_split(
    test_df: pd.DataFrame,
    corrupted_images_cache: Dict[str, np.ndarray],
    segmenter: WeakROIThresholdSegmenter,
    extractor: DefectFeatureExtractor
) -> pd.DataFrame:
    """
    Recomputes derived handcrafted features for all test defects on corrupted imagery.
    Maintains exact defect ordering and preserves ground-truth metadata.
    """
    recomputed_rows = []
    for idx in range(len(test_df)):
        row = test_df.iloc[idx]
        img_name = row["image_filename"]
        img = corrupted_images_cache[img_name]

        bbox = (float(row["bbox_xmin"]), float(row["bbox_ymin"]), float(row["bbox_xmax"]), float(row["bbox_ymax"]))
        mask = segmenter.segment_roi(img, bbox)
        feats = extractor.extract(img, mask, bbox=bbox)

        new_row = {
            "image_filename": img_name,
            "bbox_xmin": bbox[0],
            "bbox_ymin": bbox[1],
            "bbox_xmax": bbox[2],
            "bbox_ymax": bbox[3],
            "defect_class": row["defect_class"]
        }
        new_row.update(feats)
        recomputed_rows.append(new_row)

    df_recomp = pd.DataFrame(recomputed_rows)
    df_prep = prepare_38d_feature_dataframe(df_recomp)
    return df_prep.fillna(0.0)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Main Robustness & Ablation Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def run_task03_pipeline(
    config_path: str = "configs/robustness_ablation_config.json",
    features_csv: str = "data/processed/defect_features.csv",
    splits_dir: str = "data/splits",
    images_dir: str = "data/raw/NEU-DET/IMAGES",
    output_dir: str = "reports/task03_robustness_ablation"
):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    splits_path = Path(splits_dir)
    img_path = Path(images_dir)

    train_files = set(Path(f).name for f in open(splits_path / "train.txt").read().splitlines() if f.strip())
    val_files = set(Path(f).name for f in open(splits_path / "val.txt").read().splitlines() if f.strip())
    test_files = set(Path(f).name for f in open(splits_path / "test.txt").read().splitlines() if f.strip())

    logger.info("Loading feature dataset and computing ground truth severity targets...")
    df_raw = pd.read_csv(features_csv)
    calc = TransparentSeverityIndexCalculator()

    scores = []
    cat_ids = []
    for _, r in df_raw.iterrows():
        s = calc.compute_severity_score(r)
        _, cid = calc.get_severity_category(s)
        scores.append(s)
        cat_ids.append(cid)

    df_raw["severity_score"] = scores
    df_raw["severity_id"] = cat_ids

    train_df = df_raw[df_raw["image_filename"].isin(train_files)].reset_index(drop=True)
    val_df = df_raw[df_raw["image_filename"].isin(val_files)].reset_index(drop=True)
    test_df = df_raw[df_raw["image_filename"].isin(test_files)].reset_index(drop=True)

    logger.info(f"Verified dataset partitions: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")

    device = torch.device("cpu")

    # Load frozen calibrator
    calibrator = ConformalPredictionCalibrator()
    calibrator.load("models/multimodal_conformal_calibrator.json")
    q_hat_frozen = calibrator.q_hat
    logger.info(f"Loaded frozen clean-validation conformal calibrator: q_hat = {q_hat_frozen:.4f}")

    # Load existing clean-trained models
    multimodal_model = MultimodalSeverityFusionModel(feature_dim=len(FEATURE_COLS_38), pretrained=False).to(device)
    multimodal_model.load_state_dict(torch.load("models/multimodal_severity_model.pt", map_location=device))
    multimodal_model.eval()

    efficientnet_model = EfficientNetV2SeverityModel(pretrained=False).to(device)
    efficientnet_model.load_state_dict(torch.load("models/severity_efficientnet_v2.pt", map_location=device))
    efficientnet_model.eval()

    # Pre-load clean test images into memory for high-throughput corruption
    logger.info("Pre-loading 269 clean test images into memory...")
    clean_test_images: Dict[str, np.ndarray] = {}
    for img_name in test_df["image_filename"].unique():
        p = img_path / img_name
        im = cv2.imread(str(p))
        clean_test_images[img_name] = im if im is not None else np.zeros((200, 200, 3), dtype=np.uint8)

    # Clean test scaler (fitted on clean train partition)
    clean_scaler = FeatureStandardScaler.load("models/multimodal_feature_scaler.json")
    X_test_tab_clean = clean_scaler.transform(test_df)

    segmenter = WeakROIThresholdSegmenter()
    extractor = DefectFeatureExtractor(include_texture=True)

    # ─────────────────────────────────────────────────────────────────────────
    # EXPERIMENT A: ROBUSTNESS UNDER 21 CONDITIONS
    # ─────────────────────────────────────────────────────────────────────────
    logger.info("="*70)
    logger.info("STARTING EXPERIMENT A: ROBUSTNESS UNDER 21 CONDITIONS")
    logger.info("="*70)

    conditions = [cfg["robustness_experiment"]["baseline"]] + cfg["robustness_experiment"]["corruptions"]
    assert len(conditions) == 21, f"Expected 21 conditions, got {len(conditions)}"

    # RF Baseline on 30 features (clean-trained)
    FEATURE_COLS_30 = [
        "defect_area_px", "bbox_area_px", "area_ratio", "bbox_fill_ratio",
        "perimeter", "length_px", "width_px", "aspect_ratio", "circularity",
        "compactness", "eccentricity", "orientation", "solidity", "extent",
        "equivalent_diameter", "connected_components_count", "mean_intensity",
        "std_intensity", "skewness", "kurtosis", "min_intensity", "max_intensity",
        "intensity_range", "local_contrast", "glcm_contrast", "glcm_correlation",
        "glcm_energy", "glcm_homogeneity", "lbp_mean", "lbp_std"
    ]
    rf_clean = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_clean.fit(train_df[FEATURE_COLS_30].values, train_df["severity_id"].values)

    grade_centers = np.array([12.5, 35.0, 53.5, 81.0])

    robustness_records = []
    clean_predictions_cache = {}

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    to_tensor = transforms.ToTensor()

    per_defect_rows = []

    for cond_idx, cond in enumerate(conditions):
        cond_name = cond["name"]
        cond_family = cond.get("family", "baseline")
        cond_param = cond.get("param", 0)
        logger.info(f"[{cond_idx+1}/21] Evaluating Condition: {cond_name} ({cond_family}, param={cond_param})...")

        # 1. Generate Corrupted Images in Memory
        corrupted_images = {}
        for img_name, clean_im in clean_test_images.items():
            corrupted_images[img_name] = get_corrupted_image(clean_im, cond, seed=42)

        # 2. Extract visual crops and embeddings
        corrupted_crops = []
        pad = 10
        for i in range(len(test_df)):
            row = test_df.iloc[i]
            im = corrupted_images[row["image_filename"]]
            h, w = im.shape[:2]
            x1 = max(0, int(round(row["bbox_xmin"])) - pad)
            y1 = max(0, int(round(row["bbox_ymin"])) - pad)
            x2 = min(w, int(round(row["bbox_xmax"])) + pad)
            y2 = min(h, int(round(row["bbox_ymax"])) + pad)
            crop = im[y1:y2, x1:x2] if (x2 - x1) >= 2 and (y2 - y1) >= 2 else im
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crop_resized = cv2.resize(crop_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
            corrupted_crops.append(normalize(to_tensor(crop_resized)))

        # Extract EfficientNet pooled embeddings in batches of 32
        vis_emb_list = []
        with torch.no_grad():
            for b_idx in range(0, len(corrupted_crops), 32):
                b_tensor = torch.stack(corrupted_crops[b_idx:b_idx+32], dim=0)
                feat_map = multimodal_model.visual_backbone(b_tensor)
                vis_emb_list.append(torch.flatten(multimodal_model.avgpool(feat_map), 1))
        vis_embs = torch.cat(vis_emb_list, dim=0)

        # 3. Multimodal Input Consistency: Recompute tabular features from corrupted imagery
        df_recomputed = recompute_features_for_test_split(test_df, corrupted_images, segmenter, extractor)
        X_test_tab_recomputed = clean_scaler.transform(df_recomputed)
        T_tab_recomputed = torch.tensor(X_test_tab_recomputed, dtype=torch.float32)
        T_tab_clean = torch.tensor(X_test_tab_clean, dtype=torch.float32)

        # 4. Evaluate Paradigms:
        # A. Multimodal (Recomputed Features) — Primary Experiment
        mc_scores_recomp = []
        mc_logits_recomp = []
        torch.manual_seed(42)
        for _ in range(25):
            with torch.no_grad():
                s_p, l_p = multimodal_model.forward_from_embeddings(vis_embs, T_tab_recomputed, mode="fused", enable_mc_dropout=True)
                mc_scores_recomp.append(s_p.numpy())
                mc_logits_recomp.append(l_p.numpy())

        s_arr_recomp = np.stack(mc_scores_recomp, axis=0) # [25, 644]
        l_arr_recomp = np.stack(mc_logits_recomp, axis=0)
        pred_s_multi = np.mean(s_arr_recomp, axis=0)
        std_multi = np.std(s_arr_recomp, axis=0)
        pred_c_multi = np.argmax(np.mean(l_arr_recomp, axis=0), axis=-1)

        # Conformal interval with frozen q_hat
        lo_multi, hi_multi = calibrator.predict_interval(pred_s_multi, std_multi)
        cov_multi = float(np.mean((test_df["severity_score"].values >= lo_multi) & (test_df["severity_score"].values <= hi_multi)) * 100.0)
        width_multi = float(np.mean(hi_multi - lo_multi))

        # B. Image-Only EfficientNet (Standalone Model) in batches of 32
        with torch.no_grad():
            s_eff_list, l_eff_list = [], []
            for b_idx in range(0, len(corrupted_crops), 32):
                b_tensor = torch.stack(corrupted_crops[b_idx:b_idx+32], dim=0)
                s_b, l_b = efficientnet_model(b_tensor)
                s_eff_list.append(s_b)
                l_eff_list.append(l_b)
            pred_s_eff = torch.cat(s_eff_list, dim=0).numpy()
            pred_c_eff = torch.argmax(torch.cat(l_eff_list, dim=0), dim=-1).numpy()

        # C. Feature-Only Random Forest (Recomputed 30 features)
        X_rf_recomputed = df_recomputed[FEATURE_COLS_30].values
        rf_probs_recomp = rf_clean.predict_proba(X_rf_recomputed)
        pred_s_rf = np.dot(rf_probs_recomp, grade_centers)
        pred_c_rf = rf_clean.predict(X_rf_recomputed)

        # D. Multimodal Fixed Features (Diagnostic Mismatch Experiment)
        with torch.no_grad():
            s_mism, l_mism = multimodal_model.forward_from_embeddings(vis_embs, T_tab_clean, mode="fused", enable_mc_dropout=False)
            pred_s_mism = s_mism.numpy()
            pred_c_mism = torch.argmax(l_mism, dim=-1).numpy()

        # Store clean predictions as reference baseline
        if cond_name == "clean_baseline":
            clean_predictions_cache["multimodal_s"] = pred_s_multi
            clean_predictions_cache["multimodal_c"] = pred_c_multi
            clean_predictions_cache["image_s"] = pred_s_eff
            clean_predictions_cache["image_c"] = pred_c_eff
            clean_predictions_cache["rf_s"] = pred_s_rf
            clean_predictions_cache["rf_c"] = pred_c_rf

        # Compute prediction shifts and grade changes
        shift_multi = float(np.mean(np.abs(pred_s_multi - clean_predictions_cache["multimodal_s"])))
        grade_change_multi = float(np.mean(pred_c_multi != clean_predictions_cache["multimodal_c"]) * 100.0)

        shift_eff = float(np.mean(np.abs(pred_s_eff - clean_predictions_cache["image_s"])))
        grade_change_eff = float(np.mean(pred_c_eff != clean_predictions_cache["image_c"]) * 100.0)

        shift_rf = float(np.mean(np.abs(pred_s_rf - clean_predictions_cache["rf_s"])))
        grade_change_rf = float(np.mean(pred_c_rf != clean_predictions_cache["rf_c"]) * 100.0)

        y_true_s = test_df["severity_score"].values
        y_true_c = test_df["severity_id"].values

        # Record metrics for each paradigm
        paradigms = [
            ("multimodal_recomputed", pred_s_multi, pred_c_multi, shift_multi, grade_change_multi, float(np.mean(std_multi)), cov_multi, width_multi),
            ("image_only_efficientnet", pred_s_eff, pred_c_eff, shift_eff, grade_change_eff, np.nan, np.nan, np.nan),
            ("feature_only_rf", pred_s_rf, pred_c_rf, shift_rf, grade_change_rf, np.nan, np.nan, np.nan),
            ("multimodal_fixed_diagnostic", pred_s_mism, pred_c_mism, float(np.mean(np.abs(pred_s_mism - clean_predictions_cache["multimodal_s"]))), float(np.mean(pred_c_mism != clean_predictions_cache["multimodal_c"]) * 100.0), np.nan, np.nan, np.nan)
        ]

        for p_name, p_s, p_c, p_shift, p_grade_chg, p_unc, p_cov, p_w in paradigms:
            m = compute_metrics(y_true_s, p_s, y_true_c, p_c)
            rec = {
                "condition_name": cond_name,
                "corruption_family": cond_family,
                "corruption_param": cond_param,
                "model_paradigm": p_name,
                "mae": m["mae"],
                "rmse": m["rmse"],
                "r2": m["r2"],
                "pearson_r": m["pearson_r"],
                "spearman_rho": m["spearman_rho"],
                "accuracy_pct": m["accuracy_pct"],
                "macro_f1": m["macro_f1"],
                "qwk": m["qwk"],
                "mean_prediction_shift_pts": round(p_shift, 4),
                "grade_change_rate_pct": round(p_grade_chg, 2),
                "mean_epistemic_std_pts": round(p_unc, 4) if not np.isnan(p_unc) else None,
                "conformal_coverage_pct": round(p_cov, 2) if not np.isnan(p_cov) else None,
                "mean_conformal_width_pts": round(p_w, 3) if not np.isnan(p_w) else None
            }
            robustness_records.append(rec)

        # Store per-defect predictions for primary model under condition
        for d_i in range(len(test_df)):
            per_defect_rows.append({
                "condition_name": cond_name,
                "defect_index": d_i,
                "image_filename": test_df.iloc[d_i]["image_filename"],
                "defect_class": test_df.iloc[d_i]["defect_class"],
                "true_severity": round(float(y_true_s[d_i]), 3),
                "true_grade": int(y_true_c[d_i]),
                "pred_severity_multi": round(float(pred_s_multi[d_i]), 3),
                "pred_grade_multi": int(pred_c_multi[d_i]),
                "epistemic_std": round(float(std_multi[d_i]), 3),
                "conformal_lower": round(float(lo_multi[d_i]), 3),
                "conformal_upper": round(float(hi_multi[d_i]), 3),
                "is_conformal_covered": bool(lo_multi[d_i] <= y_true_s[d_i] <= hi_multi[d_i])
            })

    robustness_df = pd.DataFrame(robustness_records)
    robustness_df.to_csv(out_path / "robustness_results.csv", index=False)
    logger.info(f"Saved: {out_path / 'robustness_results.csv'}")

    per_defect_df = pd.DataFrame(per_defect_rows)
    per_defect_df.to_csv(out_path / "per_defect_corruption_predictions.csv", index=False)
    logger.info(f"Saved: {out_path / 'per_defect_corruption_predictions.csv'}")

    # ─────────────────────────────────────────────────────────────────────────
    # AUXILIARY EXPERIMENT: DETECTION ROBUSTNESS (YOLO)
    # ─────────────────────────────────────────────────────────────────────────
    logger.info("="*70)
    logger.info("RUNNING AUXILIARY EXPERIMENT: DETECTION ROBUSTNESS (YOLO)")
    logger.info("="*70)
    try:
        from ultralytics import YOLO
        yolo_model = YOLO("models/detector_yolo.pt")

        det_eval_conditions = [
            {"family": "baseline", "name": "clean_baseline", "param": 0},
            {"family": "gaussian_noise", "name": "gauss_noise_15", "param": 15},
            {"family": "gaussian_blur", "name": "gauss_blur_1.5", "param": 1.5},
            {"family": "multiplicative_brightness", "name": "mult_brightness_0.8", "param": 0.8},
            {"family": "additive_brightness", "name": "add_brightness_-40", "param": -40},
            {"family": "contrast_variation", "name": "contrast_0.70", "param": 0.70}
        ]

        det_results = {}
        for d_cond in det_eval_conditions:
            c_name = d_cond["name"]
            total_boxes_detected = 0
            mean_confs = []

            for img_name, clean_im in clean_test_images.items():
                corrupted_im = get_corrupted_image(clean_im, d_cond, seed=42)
                preds = yolo_model.predict(corrupted_im, conf=0.25, verbose=False)
                boxes = preds[0].boxes
                total_boxes_detected += len(boxes)
                if len(boxes) > 0:
                    mean_confs.extend(boxes.conf.cpu().numpy().tolist())

            det_results[c_name] = {
                "condition_name": c_name,
                "corruption_family": d_cond["family"],
                "total_defects_detected": int(total_boxes_detected),
                "ground_truth_test_defects": 644,
                "detection_yield_pct": round(float(total_boxes_detected / 644) * 100.0, 2),
                "mean_detection_confidence": round(float(np.mean(mean_confs)), 4) if mean_confs else 0.0
            }

        with open(out_path / "detection_robustness_results.json", "w", encoding="utf-8") as f:
            json.dump(det_results, f, indent=4)
        logger.info(f"Saved: {out_path / 'detection_robustness_results.json'}")
    except Exception as e:
        logger.warning(f"Detection robustness evaluation encountered non-fatal error: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # EXPERIMENT B: SYSTEMATIC FEATURE-GROUP & MODEL ABLATION
    # ─────────────────────────────────────────────────────────────────────────
    logger.info("="*70)
    logger.info("STARTING EXPERIMENT B: FEATURE-GROUP & MODEL ABLATION")
    logger.info("="*70)

    # Pre-extract clean visual embeddings for Train, Val, and Test to enable ultra-fast MLP training
    logger.info("Pre-extracting visual embeddings for ablation retraining...")
    def extract_embs(df_split: pd.DataFrame) -> torch.Tensor:
        split_img_cache = {}
        crops = []
        for i in range(len(df_split)):
            row = df_split.iloc[i]
            img_name = row["image_filename"]
            if img_name not in split_img_cache:
                p = img_path / img_name
                im = cv2.imread(str(p))
                split_img_cache[img_name] = im if im is not None else np.zeros((200, 200, 3), dtype=np.uint8)
            im = split_img_cache[img_name]
            h, w = im.shape[:2]
            x1 = max(0, int(round(row["bbox_xmin"])) - pad)
            y1 = max(0, int(round(row["bbox_ymin"])) - pad)
            x2 = min(w, int(round(row["bbox_xmax"])) + pad)
            y2 = min(h, int(round(row["bbox_ymax"])) + pad)
            crop = im[y1:y2, x1:x2] if (x2 - x1) >= 2 and (y2 - y1) >= 2 else im
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crops.append(normalize(to_tensor(cv2.resize(crop_rgb, (224, 224)))))

        vis_emb_list = []
        with torch.no_grad():
            for b_idx in range(0, len(crops), 32):
                batch_tensor = torch.stack(crops[b_idx:b_idx+32], dim=0)
                feat_map = multimodal_model.visual_backbone(batch_tensor)
                pooled = multimodal_model.avgpool(feat_map)
                vis_emb_list.append(torch.flatten(pooled, 1))
        return torch.cat(vis_emb_list, dim=0)

    X_train_vis = extract_embs(train_df)
    X_val_vis = extract_embs(val_df)
    X_test_vis = extract_embs(test_df)

    y_tr_s = torch.tensor(train_df["severity_score"].values, dtype=torch.float32)
    y_tr_c = torch.tensor(train_df["severity_id"].values, dtype=torch.long)
    y_va_s = torch.tensor(val_df["severity_score"].values, dtype=torch.float32)
    y_va_c = torch.tensor(val_df["severity_id"].values, dtype=torch.long)

    # Feature Group Dictionary
    F_GROUPS = cfg["feature_groups"]
    TARGET_CONSTITUENTS = set(cfg["target_constituent_features"])

    ablation_definitions = [
        ("Abl-01_Full_38D", FEATURE_COLS_38, "Full 38-D Baseline"),
        ("Abl-02_No_BBox", F_GROUPS["geometry"] + F_GROUPS["intensity"] + F_GROUPS["texture"], "Drops spatial coordinates (30 features)"),
        ("Abl-03_No_Geometry", F_GROUPS["bounding_box"] + F_GROUPS["intensity"] + F_GROUPS["texture"], "Drops 16 morphological features (22 features)"),
        ("Abl-04_No_Intensity", F_GROUPS["bounding_box"] + F_GROUPS["geometry"] + F_GROUPS["texture"], "Drops 8 radiometric features (30 features)"),
        ("Abl-05_No_Texture", F_GROUPS["bounding_box"] + F_GROUPS["geometry"] + F_GROUPS["intensity"], "Drops 6 GLCM/LBP texture features (32 features)"),
        ("Abl-06_Geometry_Only", F_GROUPS["geometry"], "Only 16 morphological features"),
        ("Abl-07_Intensity_Only", F_GROUPS["intensity"], "Only 8 intensity features"),
        ("Abl-08_Texture_Only", F_GROUPS["texture"], "Only 6 texture features"),
        ("Abl-09_BBox_Only", F_GROUPS["bounding_box"], "Only 8 spatial coordinates"),
        ("Abl-10_Target_Decoupled_34D", [c for c in FEATURE_COLS_38 if c not in TARGET_CONSTITUENTS], "Withholds the 4 target formula constituents (34 features)")
    ]

    seeds = cfg.get("random_seeds", [42, 123, 456])
    ablation_rows = []

    for abl_id, feat_subset, desc in ablation_definitions:
        logger.info(f"Retraining Ablation: {abl_id} ({len(feat_subset)} features across {len(seeds)} seeds)...")

        # 1. Fit FeatureStandardScaler on Train Split only (Zero Leakage)
        sub_scaler = FeatureStandardScaler(feature_names=feat_subset)
        sub_scaler.fit(train_df)

        X_tr_tab = torch.tensor(sub_scaler.transform(train_df), dtype=torch.float32)
        X_va_tab = torch.tensor(sub_scaler.transform(val_df), dtype=torch.float32)
        X_te_tab = torch.tensor(sub_scaler.transform(test_df), dtype=torch.float32)

        # Retrain Random Forest across seeds
        rf_mae_list, rf_r2_list, rf_acc_list, rf_f1_list, rf_qwk_list = [], [], [], [], []
        for s in seeds:
            rf_m = RandomForestClassifier(n_estimators=100, random_state=s)
            rf_m.fit(sub_scaler.transform(train_df), train_df["severity_id"].values)
            probs = rf_m.predict_proba(sub_scaler.transform(test_df))
            preds_s = np.dot(probs, grade_centers)
            preds_c = rf_m.predict(sub_scaler.transform(test_df))

            m_rf = compute_metrics(y_true_s, preds_s, y_true_c, preds_c)
            rf_mae_list.append(m_rf["mae"])
            rf_r2_list.append(m_rf["r2"])
            rf_acc_list.append(m_rf["accuracy_pct"])
            rf_f1_list.append(m_rf["macro_f1"])
            rf_qwk_list.append(m_rf["qwk"])

        # Retrain Multimodal Fusion Model across seeds
        mm_mae_list, mm_r2_list, mm_acc_list, mm_f1_list, mm_qwk_list = [], [], [], [], []
        train_ds = TensorDataset(X_train_vis, X_tr_tab, y_tr_s, y_tr_c)
        val_ds = TensorDataset(X_val_vis, X_va_tab, y_va_s, y_va_c)
        train_ld = DataLoader(train_ds, batch_size=64, shuffle=True)

        for s in seeds:
            torch.manual_seed(s)
            model_abl = MultimodalSeverityFusionModel(
                feature_dim=len(feat_subset),
                visual_dim=1280,
                visual_proj_dim=256,
                tabular_proj_dim=128,
                fusion_dim=128,
                num_classes=4,
                dropout_rate=0.3,
                pretrained=False
            ).to(device)

            trainable_params = (
                list(model_abl.visual_proj.parameters()) +
                list(model_abl.tabular_proj.parameters()) +
                list(model_abl.fusion_mlp.parameters()) +
                list(model_abl.regression_head.parameters()) +
                list(model_abl.classification_head.parameters())
            )
            optimizer = torch.optim.AdamW(trainable_params, lr=1e-3, weight_decay=1e-4)
            criterion_reg = nn.SmoothL1Loss()
            criterion_cls = nn.CrossEntropyLoss()

            best_val_mae = float("inf")
            best_weights = None

            for epoch in range(1, 16):
                model_abl.train()
                for v_b, t_b, s_b, c_b in train_ld:
                    optimizer.zero_grad()
                    p_s, p_c = model_abl.forward_from_embeddings(v_b, t_b, mode="fused", enable_mc_dropout=False)
                    loss = criterion_reg(p_s, s_b) + 0.5 * criterion_cls(p_c, c_b)
                    loss.backward()
                    optimizer.step()

                # Validation selection
                model_abl.eval()
                with torch.no_grad():
                    val_s, _ = model_abl.forward_from_embeddings(X_val_vis, X_va_tab, mode="fused", enable_mc_dropout=False)
                    val_mae = float(mean_absolute_error(val_df["severity_score"].values, val_s.numpy()))
                    if val_mae < best_val_mae:
                        best_val_mae = val_mae
                        best_weights = {k: v.cpu().clone() for k, v in model_abl.state_dict().items()}

            # Test evaluation on best checkpoint
            model_abl.load_state_dict(best_weights)
            model_abl.eval()
            with torch.no_grad():
                test_s, test_l = model_abl.forward_from_embeddings(X_test_vis, X_te_tab, mode="fused", enable_mc_dropout=False)
                m_mm = compute_metrics(y_true_s, test_s.numpy(), y_true_c, torch.argmax(test_l, dim=-1).numpy())
                mm_mae_list.append(m_mm["mae"])
                mm_r2_list.append(m_mm["r2"])
                mm_acc_list.append(m_mm["accuracy_pct"])
                mm_f1_list.append(m_mm["macro_f1"])
                mm_qwk_list.append(m_mm["qwk"])

        ablation_rows.append({
            "ablation_id": abl_id,
            "feature_count": len(feat_subset),
            "description": desc,
            # Multimodal Metrics (Mean +/- Std)
            "multimodal_mae_mean": round(float(np.mean(mm_mae_list)), 4),
            "multimodal_mae_std": round(float(np.std(mm_mae_list)), 4),
            "multimodal_r2_mean": round(float(np.mean(mm_r2_list)), 4),
            "multimodal_r2_std": round(float(np.std(mm_r2_list)), 4),
            "multimodal_accuracy_mean": round(float(np.mean(mm_acc_list)), 2),
            "multimodal_accuracy_std": round(float(np.std(mm_acc_list)), 2),
            "multimodal_macro_f1_mean": round(float(np.mean(mm_f1_list)), 4),
            "multimodal_macro_f1_std": round(float(np.std(mm_f1_list)), 4),
            "multimodal_qwk_mean": round(float(np.mean(mm_qwk_list)), 4),
            "multimodal_qwk_std": round(float(np.std(mm_qwk_list)), 4),
            # Random Forest Metrics (Mean +/- Std)
            "rf_mae_mean": round(float(np.mean(rf_mae_list)), 4),
            "rf_mae_std": round(float(np.std(rf_mae_list)), 4),
            "rf_r2_mean": round(float(np.mean(rf_r2_list)), 4),
            "rf_r2_std": round(float(np.std(rf_r2_list)), 4),
            "rf_accuracy_mean": round(float(np.mean(rf_acc_list)), 2),
            "rf_accuracy_std": round(float(np.std(rf_acc_list)), 2),
            "rf_macro_f1_mean": round(float(np.mean(rf_f1_list)), 4),
            "rf_macro_f1_std": round(float(np.std(rf_f1_list)), 4),
            "rf_qwk_mean": round(float(np.mean(rf_qwk_list)), 4),
            "rf_qwk_std": round(float(np.std(rf_qwk_list)), 4)
        })

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(out_path / "ablation_results.csv", index=False)
    logger.info(f"Saved: {out_path / 'ablation_results.csv'}")

    # ─────────────────────────────────────────────────────────────────────────
    # 5. VISUALIZATIONS (8 Publication-Quality Figures, 300 DPI)
    # ─────────────────────────────────────────────────────────────────────────
    logger.info("Generating 8 publication-quality visualizations (300 DPI)...")

    # Figure 1: Clean vs Corrupted Overall Performance Across Corruption Families
    fig, ax = plt.subplots(figsize=(10, 5))
    families = ["gaussian_noise", "gaussian_blur", "multiplicative_brightness", "additive_brightness", "contrast_variation"]
    family_labels = ["Gaussian Noise", "Gaussian Blur", "Mult. Brightness", "Add. Brightness", "Contrast Variation"]

    clean_row = robustness_df[(robustness_df["condition_name"] == "clean_baseline") & (robustness_df["model_paradigm"] == "multimodal_recomputed")].iloc[0]
    clean_mae = clean_row["mae"]

    fam_data = []
    for f, f_lab in zip(families, family_labels):
        sub = robustness_df[(robustness_df["corruption_family"] == f) & (robustness_df["model_paradigm"] == "multimodal_recomputed")]
        fam_data.append({
            "Family": f_lab,
            "Mean MAE": sub["mae"].mean(),
            "Min MAE": sub["mae"].min(),
            "Max MAE": sub["mae"].max()
        })
    df_fam = pd.DataFrame(fam_data)

    x = np.arange(len(families))
    ax.bar(x, df_fam["Mean MAE"], yerr=[df_fam["Mean MAE"] - df_fam["Min MAE"], df_fam["Max MAE"] - df_fam["Mean MAE"]], capsize=5, color="#1f77b4", alpha=0.85, label="Corrupted Severity MAE")
    ax.axhline(clean_mae, color="#d62728", linestyle="--", linewidth=2, label=f"Clean Baseline MAE ({clean_mae:.3f} pts)")
    ax.set_xticks(x)
    ax.set_xticklabels(family_labels, rotation=15, ha="right")
    ax.set_ylabel("Severity Mean Absolute Error (points)")
    ax.set_title("Multimodal Severity Robustness Across 5 Corruption Families (20 Conditions)", fontweight="bold")
    ax.legend(frameon=True, facecolor="white")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    fig.savefig(out_path / "clean_vs_corrupted_performance.png")
    plt.close(fig)

    # Figure 2: Gaussian Noise Robustness Curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    noise_sub = robustness_df[robustness_df["corruption_family"].isin(["gaussian_noise", "baseline"])].copy()
    noise_params = [0, 5, 10, 15, 25]

    for p_name, color, label in [
        ("multimodal_recomputed", "#1f77b4", "Multimodal (Recomputed)"),
        ("image_only_efficientnet", "#ff7f0e", "Image-Only (EfficientNet)"),
        ("feature_only_rf", "#2ca02c", "Feature-Only (Random Forest)"),
        ("multimodal_fixed_diagnostic", "#9467bd", "Multimodal (Fixed Features Mismatch)")
    ]:
        p_df = noise_sub[noise_sub["model_paradigm"] == p_name].sort_values("corruption_param")
        ax1.plot(p_df["corruption_param"], p_df["mae"], marker="o", linewidth=2, color=color, label=label)
        ax2.plot(p_df["corruption_param"], p_df["accuracy_pct"], marker="s", linewidth=2, color=color, label=label)

    ax1.set_title("Regression Error vs. Gaussian Noise", fontweight="bold")
    ax1.set_xlabel(r"Gaussian Noise $\sigma$ (intensity scale [0–255])")
    ax1.set_ylabel("Continuous Severity MAE (points)")
    ax1.legend(frameon=True, facecolor="white")
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.set_title("Ordinal Accuracy vs. Gaussian Noise", fontweight="bold")
    ax2.set_xlabel(r"Gaussian Noise $\sigma$ (intensity scale [0–255])")
    ax2.set_ylabel("Ordinal Classification Accuracy (%)")
    ax2.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(out_path / "gaussian_noise_robustness.png")
    plt.close(fig)

    # Figure 3: Gaussian Blur Robustness Curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    blur_sub = robustness_df[robustness_df["corruption_family"].isin(["gaussian_blur", "baseline"])].copy()

    for p_name, color, label in [
        ("multimodal_recomputed", "#1f77b4", "Multimodal (Recomputed)"),
        ("image_only_efficientnet", "#ff7f0e", "Image-Only (EfficientNet)"),
        ("feature_only_rf", "#2ca02c", "Feature-Only (Random Forest)"),
        ("multimodal_fixed_diagnostic", "#9467bd", "Multimodal (Fixed Features Mismatch)")
    ]:
        p_df = blur_sub[blur_sub["model_paradigm"] == p_name].sort_values("corruption_param")
        ax1.plot(p_df["corruption_param"], p_df["mae"], marker="o", linewidth=2, color=color, label=label)
        ax2.plot(p_df["corruption_param"], p_df["accuracy_pct"], marker="s", linewidth=2, color=color, label=label)

    ax1.set_title("Regression Error vs. Gaussian Blur", fontweight="bold")
    ax1.set_xlabel(r"Gaussian Kernel $\sigma$ (pixels)")
    ax1.set_ylabel("Continuous Severity MAE (points)")
    ax1.legend(frameon=True, facecolor="white")
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.set_title("Ordinal Accuracy vs. Gaussian Blur", fontweight="bold")
    ax2.set_xlabel(r"Gaussian Kernel $\sigma$ (pixels)")
    ax2.set_ylabel("Ordinal Classification Accuracy (%)")
    ax2.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(out_path / "gaussian_blur_robustness.png")
    plt.close(fig)

    # Figure 4: Brightness & Contrast Robustness Comparison
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))

    # Multiplicative Brightness
    mb_df = robustness_df[(robustness_df["corruption_family"] == "multiplicative_brightness") & (robustness_df["model_paradigm"] == "multimodal_recomputed")].sort_values("corruption_param")
    ax1.plot(mb_df["corruption_param"], mb_df["mae"], marker="o", color="#1f77b4", linewidth=2)
    ax1.axhline(clean_mae, color="#d62728", linestyle="--", label="Clean Baseline")
    ax1.set_title("Multiplicative Brightness", fontweight="bold")
    ax1.set_xlabel(r"Scale Factor $\alpha$")
    ax1.set_ylabel("Severity MAE (pts)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(frameon=True, facecolor="white")

    # Additive Brightness
    ab_df = robustness_df[(robustness_df["corruption_family"] == "additive_brightness") & (robustness_df["model_paradigm"] == "multimodal_recomputed")].sort_values("corruption_param")
    ax2.plot(ab_df["corruption_param"], ab_df["mae"], marker="s", color="#ff7f0e", linewidth=2)
    ax2.axhline(clean_mae, color="#d62728", linestyle="--")
    ax2.set_title("Additive Brightness", fontweight="bold")
    ax2.set_xlabel(r"Shift Delta $\delta$ (intensity counts)")
    ax2.grid(True, linestyle=":", alpha=0.6)

    # Contrast Variation
    cv_df = robustness_df[(robustness_df["corruption_family"] == "contrast_variation") & (robustness_df["model_paradigm"] == "multimodal_recomputed")].sort_values("corruption_param")
    ax3.plot(cv_df["corruption_param"], cv_df["mae"], marker="^", color="#2ca02c", linewidth=2)
    ax3.axhline(clean_mae, color="#d62728", linestyle="--")
    ax3.set_title("Contrast Variation", fontweight="bold")
    ax3.set_xlabel(r"Contrast Scale $\gamma$")
    ax3.grid(True, linestyle=":", alpha=0.6)

    fig.suptitle("Illumination & Contrast Perturbation Response", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path / "brightness_contrast_robustness.png")
    plt.close(fig)

    # Figure 5: Paradigm Robustness Comparison (All 21 Conditions)
    fig, ax = plt.subplots(figsize=(14, 6))
    cond_order = [c["name"] for c in conditions]
    p_comp = robustness_df.pivot(index="condition_name", columns="model_paradigm", values="mae").reindex(cond_order)

    x = np.arange(len(cond_order))
    w = 0.20
    ax.bar(x - 1.5*w, p_comp["multimodal_recomputed"], w, label="Multimodal (Recomputed)", color="#1f77b4")
    ax.bar(x - 0.5*w, p_comp["feature_only_rf"], w, label="Feature-Only RF (Recomputed)", color="#2ca02c")
    ax.bar(x + 0.5*w, p_comp["multimodal_fixed_diagnostic"], w, label="Multimodal (Fixed Features Mismatch)", color="#9467bd")
    ax.bar(x + 1.5*w, p_comp["image_only_efficientnet"], w, label="Image-Only EfficientNet", color="#ff7f0e")

    ax.set_xticks(x)
    ax.set_xticklabels(cond_order, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Continuous Severity MAE (points)")
    ax.set_title("Cross-Paradigm Robustness Comparison Across All 21 Conditions", fontweight="bold")
    ax.legend(frameon=True, facecolor="white", loc="upper left")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(out_path / "paradigm_robustness_comparison.png")
    plt.close(fig)

    # Figure 6: Feature Group Ablation Chart (MAE and Macro F1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    abl_labels = [row["ablation_id"].replace("Abl-", "").replace("_", "\n") for _, row in ablation_df.iterrows()]
    x = np.arange(len(ablation_df))

    # MAE comparison
    ax1.bar(x - 0.18, ablation_df["multimodal_mae_mean"], 0.36, yerr=ablation_df["multimodal_mae_std"], capsize=4, label="Multimodal Model", color="#1f77b4", alpha=0.85)
    ax1.bar(x + 0.18, ablation_df["rf_mae_mean"], 0.36, yerr=ablation_df["rf_mae_std"], capsize=4, label="Random Forest", color="#2ca02c", alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(abl_labels, fontsize=8)
    ax1.set_ylabel("Test Severity MAE (pts) [Lower is Better]")
    ax1.set_title("Feature Ablation: Severity Regression MAE", fontweight="bold")
    ax1.legend(frameon=True, facecolor="white")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.6)

    # Macro F1 comparison
    ax2.bar(x - 0.18, ablation_df["multimodal_macro_f1_mean"], 0.36, yerr=ablation_df["multimodal_macro_f1_std"], capsize=4, label="Multimodal Model", color="#1f77b4", alpha=0.85)
    ax2.bar(x + 0.18, ablation_df["rf_macro_f1_mean"], 0.36, yerr=ablation_df["rf_macro_f1_std"], capsize=4, label="Random Forest", color="#2ca02c", alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(abl_labels, fontsize=8)
    ax2.set_ylabel("Ordinal Classification Macro F1 [Higher is Better]")
    ax2.set_title("Feature Ablation: Ordinal Classification Macro F1", fontweight="bold")
    ax2.legend(frameon=True, facecolor="white")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(out_path / "feature_group_ablation_chart.png")
    plt.close(fig)

    # Figure 7: Grade Consistency and Prediction Shift Drift
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    multi_rob = robustness_df[robustness_df["model_paradigm"] == "multimodal_recomputed"].copy()

    ax1.bar(range(len(multi_rob)), multi_rob["grade_change_rate_pct"], color="#d62728", alpha=0.75)
    ax1.set_xticks(range(len(multi_rob)))
    ax1.set_xticklabels(multi_rob["condition_name"], rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("Defects with Shifted Grade (%)")
    ax1.set_title("Ordinal Severity Grade Change Rate under Perturbation", fontweight="bold")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.6)

    ax2.bar(range(len(multi_rob)), multi_rob["mean_prediction_shift_pts"], color="#1f77b4", alpha=0.75)
    ax2.set_xticks(range(len(multi_rob)))
    ax2.set_xticklabels(multi_rob["condition_name"], rotation=45, ha="right", fontsize=8)
    ax2.set_ylabel(r"Mean Shift $|\hat{S}_{corrupt} - \hat{S}_{clean}|$ (pts)")
    ax2.set_title("Continuous Severity Drift Magnitude", fontweight="bold")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(out_path / "grade_consistency_drift.png")
    plt.close(fig)

    # Figure 8: Epistemic Uncertainty & Conformal Coverage Response
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(range(len(multi_rob)), multi_rob["mean_epistemic_std_pts"], marker="o", color="#9467bd", linewidth=2)
    ax1.set_xticks(range(len(multi_rob)))
    ax1.set_xticklabels(multi_rob["condition_name"], rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel(r"Epistemic Predictive Uncertainty $\bar{\sigma}$ (pts)")
    ax1.set_title("Epistemic Uncertainty Response under Image Corruption", fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.plot(range(len(multi_rob)), multi_rob["conformal_coverage_pct"], marker="s", color="#2ca02c", linewidth=2, label="Empirical Test Coverage")
    ax2.axhline(95.0, color="#d62728", linestyle="--", linewidth=1.5, label="Nominal Clean Guarantee (95.0%)")
    ax2.set_xticks(range(len(multi_rob)))
    ax2.set_xticklabels(multi_rob["condition_name"], rotation=45, ha="right", fontsize=8)
    ax2.set_ylabel("Conformal Interval Coverage Rate (%)")
    ax2.set_title("Conformal Coverage under Distribution Shift (Frozen q_hat)", fontweight="bold")
    ax2.legend(frameon=True, facecolor="white", loc="lower left")
    ax2.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(out_path / "uncertainty_response_under_corruption.png")
    plt.close(fig)

    # ─────────────────────────────────────────────────────────────────────────
    # 6. SUMMARY JSON DELIVERABLE
    # ─────────────────────────────────────────────────────────────────────────
    summary_data = {
        "task_name": "Task 03: Robustness Testing & Ablation Study",
        "dataset_split": {
            "test_images": 269,
            "test_defects": 644
        },
        "experiment_a_robustness_summary": {
            "total_conditions_evaluated": len(conditions),
            "clean_baseline_mae": float(clean_mae),
            "worst_corruption_condition": str(robustness_df[robustness_df["model_paradigm"] == "multimodal_recomputed"].sort_values("mae", ascending=False).iloc[0]["condition_name"]),
            "worst_corruption_mae": float(robustness_df[robustness_df["model_paradigm"] == "multimodal_recomputed"]["mae"].max()),
            "best_corruption_mae": float(robustness_df[robustness_df["model_paradigm"] == "multimodal_recomputed"]["mae"].min()),
            "mean_mae_across_all_corruptions": round(float(robustness_df[robustness_df["model_paradigm"] == "multimodal_recomputed"]["mae"].mean()), 4),
            "conformal_coverage_min_pct": float(robustness_df[robustness_df["model_paradigm"] == "multimodal_recomputed"]["conformal_coverage_pct"].min()),
            "conformal_coverage_max_pct": float(robustness_df[robustness_df["model_paradigm"] == "multimodal_recomputed"]["conformal_coverage_pct"].max()),
            "conformal_coverage_mean_pct": round(float(robustness_df[robustness_df["model_paradigm"] == "multimodal_recomputed"]["conformal_coverage_pct"].mean()), 2)
        },
        "experiment_b_ablation_summary": {
            "full_38d_multimodal_mae": float(ablation_df[ablation_df["ablation_id"] == "Abl-01_Full_38D"]["multimodal_mae_mean"].iloc[0]),
            "target_decoupled_34d_multimodal_mae": float(ablation_df[ablation_df["ablation_id"] == "Abl-10_Target_Decoupled_34D"]["multimodal_mae_mean"].iloc[0]),
            "full_38d_rf_mae": float(ablation_df[ablation_df["ablation_id"] == "Abl-01_Full_38D"]["rf_mae_mean"].iloc[0]),
            "target_decoupled_34d_rf_mae": float(ablation_df[ablation_df["ablation_id"] == "Abl-10_Target_Decoupled_34D"]["rf_mae_mean"].iloc[0]),
            "random_seeds_evaluated": seeds
        }
    }

    with open(out_path / "task03_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=4)
    logger.info(f"Saved: {out_path / 'task03_summary.json'}")

    logger.info("="*70)
    logger.info("TASK 03 EVALUATION PIPELINE COMPLETE — ALL DELIVERABLES SAVED")
    logger.info("="*70)

    return {
        "robustness_df": robustness_df,
        "ablation_df": ablation_df,
        "summary": summary_data
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Task 03 Robustness and Ablation Pipeline.")
    parser.add_argument("--config", type=str, default="configs/robustness_ablation_config.json")
    parser.add_argument("--features_csv", type=str, default="data/processed/defect_features.csv")
    parser.add_argument("--splits_dir", type=str, default="data/splits")
    parser.add_argument("--images_dir", type=str, default="data/raw/NEU-DET/IMAGES")
    parser.add_argument("--output_dir", type=str, default="reports/task03_robustness_ablation")
    args = parser.parse_args()

    run_task03_pipeline(
        config_path=args.config,
        features_csv=args.features_csv,
        splits_dir=args.splits_dir,
        images_dir=args.images_dir,
        output_dir=args.output_dir
    )
