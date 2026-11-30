#!/usr/bin/env python3
"""
Comprehensive Comparative Evaluation of Defect Severity Models.

Evaluates and benchmarks three paradigms on the identical held-out test split (644 defects)
using the exact current defect-specific target definitions:
  1. Image-Only Baseline (EfficientNet-V2 visual features)
  2. Handcrafted-Feature-Only Baseline (Random Forest on extracted descriptors)
  3. Multimodal Fused Architecture (Dual-branch EfficientNet-V2 + 38-D feature fusion)

Reports: Continuous MAE, Pearson r, Spearman rho, Ordinal Accuracy, Quadratic Weighted Kappa,
Macro F1, Epistemic Uncertainty (std), and 95% CI coverage.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    cohen_kappa_score
)
from tqdm import tqdm

# Add root directory to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import get_logger
from src.severity.index_calculator import TransparentSeverityIndexCalculator
from src.severity.ml_models import SeverityMLModelTrainer
from src.severity.multimodal_fusion import (
    MultimodalSeverityFusionModel,
    FeatureStandardScaler,
    FEATURE_COLS_38,
    prepare_38d_feature_dataframe
)
from scripts.train_severity_model import FEATURE_COLS as FEATURE_COLS_30

logger = get_logger("evaluate_multimodal")

def compute_metrics(y_true_s: np.ndarray, y_pred_s: np.ndarray, y_true_c: np.ndarray, y_pred_c: np.ndarray) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true_s, y_pred_s))
    rmse = float(np.sqrt(mean_squared_error(y_true_s, y_pred_s)))
    r2 = float(r2_score(y_true_s, y_pred_s))
    pr, _ = pearsonr(y_true_s, y_pred_s)
    sr, _ = spearmanr(y_true_s, y_pred_s)
    acc = float(accuracy_score(y_true_c, y_pred_c))
    f1 = float(f1_score(y_true_c, y_pred_c, average="macro", zero_division=0))
    qwk = float(cohen_kappa_score(y_true_c, y_pred_c, weights="quadratic"))
    ord_mae = float(mean_absolute_error(y_true_c, y_pred_c))

    return {
        "continuous_mae": round(mae, 3),
        "continuous_rmse": round(rmse, 3),
        "r2_score": round(r2, 4),
        "pearson_r": round(float(pr), 4),
        "spearman_rho": round(float(sr), 4),
        "ordinal_accuracy_pct": round(acc * 100.0, 2),
        "ordinal_macro_f1": round(f1, 4),
        "quadratic_weighted_kappa": round(qwk, 4),
        "ordinal_grade_mae": round(ord_mae, 4)
    }

def run_evaluation(
    features_csv: str | Path = "data/processed/defect_features.csv",
    splits_dir: str | Path = "data/splits",
    images_dir: str | Path = "data/raw/NEU-DET/IMAGES",
    model_path: str | Path = "models/multimodal_severity_model.pt",
    scaler_path: str | Path = "models/multimodal_feature_scaler.json",
    rf_model_path: str | Path = "models/severity_rf.pkl",
    output_report: str | Path = "reports/multimodal_comparison_metrics.json"
) -> Dict[str, Any]:
    df_raw = pd.read_csv(features_csv)
    splits_path = Path(splits_dir)
    img_path = Path(images_dir)

    test_files = set(Path(f).name for f in open(splits_path / "test.txt").read().splitlines() if f.strip())

    # Ground truth targets with current defect-specific weights
    calc = TransparentSeverityIndexCalculator()
    scores, cat_ids = [], []
    for _, row in df_raw.iterrows():
        s = calc.compute_severity_score(row)
        _, cid = calc.get_severity_category(s)
        scores.append(s)
        cat_ids.append(cid)

    df_raw["severity_score"] = scores
    df_raw["severity_id"] = cat_ids

    test_df = df_raw[df_raw["image_filename"].isin(test_files)].reset_index(drop=True)
    y_test_s = test_df["severity_score"].values
    y_test_c = test_df["severity_id"].values

    logger.info(f"Loaded held-out test split: {len(test_df)} samples.")

    # 1. Evaluate Handcrafted Feature-Only Model (Random Forest on 30 features)
    logger.info("Evaluating Paradigm 1: Handcrafted Feature-Only (Random Forest)...")
    rf_trainer = SeverityMLModelTrainer()
    rf_trainer.load(rf_model_path)
    X_test_rf = test_df[FEATURE_COLS_30].values
    rf_pred_c = rf_trainer.predict(X_test_rf)
    
    # Estimate continuous score from class probabilities and grade centres [12.5, 35.0, 53.5, 81.0]
    rf_probs = rf_trainer.predict_proba(X_test_rf)
    grade_centers = np.array([12.5, 35.0, 53.5, 81.0])
    rf_pred_s = np.dot(rf_probs, grade_centers)

    metrics_rf = compute_metrics(y_test_s, rf_pred_s, y_test_c, rf_pred_c)

    # 2. Prepare visual crops & normalized tabular features
    scaler = FeatureStandardScaler.load(scaler_path)
    X_test_tab = scaler.transform(test_df)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fusion_model = MultimodalSeverityFusionModel(
        feature_dim=len(FEATURE_COLS_38),
        visual_dim=1280,
        visual_proj_dim=256,
        tabular_proj_dim=128,
        fusion_dim=128,
        num_classes=4,
        dropout_rate=0.3,
        pretrained=False
    ).to(device)
    fusion_model.load_state_dict(torch.load(str(model_path), map_location=device))
    fusion_model.eval()

    # Pre-extract test visual embeddings
    logger.info("Extracting visual embeddings for test split...")
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    to_tensor = transforms.ToTensor()
    img_cache: Dict[str, np.ndarray] = {}
    batch_crops = []

    for idx in range(len(test_df)):
        row = test_df.iloc[idx]
        img_name = row["image_filename"]
        if img_name not in img_cache:
            p = img_path / img_name
            im = cv2.imread(str(p))
            img_cache[img_name] = cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im is not None else np.zeros((200, 200, 3), dtype=np.uint8)
        image = img_cache[img_name]
        h, w = image.shape[:2]

        pad = 10
        x1 = max(0, int(round(row["bbox_xmin"])) - pad)
        y1 = max(0, int(round(row["bbox_ymin"])) - pad)
        x2 = min(w, int(round(row["bbox_xmax"])) + pad)
        y2 = min(h, int(round(row["bbox_ymax"])) + pad)

        crop = image[y1:y2, x1:x2] if (x2 - x1) >= 2 and (y2 - y1) >= 2 else image
        crop_resized = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)
        batch_crops.append(normalize(to_tensor(crop_resized)).unsqueeze(0))

    X_test_crops = torch.cat(batch_crops, dim=0).to(device)

    # Extract pooled visual embeddings
    with torch.no_grad():
        test_vis_embs = []
        for b_start in range(0, len(X_test_crops), 32):
            b_end = min(b_start + 32, len(X_test_crops))
            feats = fusion_model.visual_backbone(X_test_crops[b_start:b_end])
            pooled = fusion_model.avgpool(feats)
            test_vis_embs.append(torch.flatten(pooled, 1))
        X_test_vis = torch.cat(test_vis_embs, dim=0)

    T_test_tab = torch.tensor(X_test_tab, dtype=torch.float32).to(device)

    # 3. Evaluate Paradigm 2: Image-Only Mode
    logger.info("Evaluating Paradigm 2: Image-Only Mode...")
    with torch.no_grad():
        pred_s_img, logits_img = fusion_model.forward_from_embeddings(
            visual_emb=X_test_vis,
            tabular_features=T_test_tab,
            mode="image_only",
            enable_mc_dropout=False
        )
        img_s = pred_s_img.cpu().numpy()
        img_c = torch.argmax(logits_img, dim=-1).cpu().numpy()

    metrics_img = compute_metrics(y_test_s, img_s, y_test_c, img_c)

    # 4. Evaluate Paradigm 3: Multimodal Fused Architecture (with MC Dropout Uncertainty)
    logger.info("Evaluating Paradigm 3: Multimodal Fused Architecture...")
    n_mc_passes = 20
    mc_scores = []
    mc_probs = []

    for _ in range(n_mc_passes):
        with torch.no_grad():
            s_pass, log_pass = fusion_model.forward_from_embeddings(
                visual_emb=X_test_vis,
                tabular_features=T_test_tab,
                mode="fused",
                enable_mc_dropout=True
            )
            mc_scores.append(s_pass.cpu().numpy())
            mc_probs.append(torch.softmax(log_pass, dim=-1).cpu().numpy())

    mc_scores_arr = np.stack(mc_scores, axis=0) # (20, N)
    mc_probs_arr = np.stack(mc_probs, axis=0)   # (20, N, 4)

    fused_s_mean = np.mean(mc_scores_arr, axis=0)
    fused_s_std = np.std(mc_scores_arr, axis=0)
    fused_probs_mean = np.mean(mc_probs_arr, axis=0)
    fused_c = np.argmax(fused_probs_mean, axis=-1)

    metrics_fused = compute_metrics(y_test_s, fused_s_mean, y_test_c, fused_c)
    metrics_fused["mean_epistemic_uncertainty_std"] = round(float(np.mean(fused_s_std)), 3)

    # Compute empirical 95% interval coverage
    ci_lo = fused_s_mean - 1.96 * fused_s_std
    ci_hi = fused_s_mean + 1.96 * fused_s_std
    coverage = np.mean((y_test_s >= ci_lo) & (y_test_s <= ci_hi)) * 100.0
    metrics_fused["raw_mc_95_ci_coverage_pct"] = round(float(coverage), 2)

    # Comparison Summary
    report_data = {
        "test_samples_count": len(test_df),
        "target_definition": "Defect-Specific Metallurgical Weighting + Quantile Categorization",
        "models_evaluated": {
            "handcrafted_features_rf": {
                "paradigm": "Feature-Only (Random Forest, 30 Descriptors)",
                "metrics": metrics_rf
            },
            "image_only_neural": {
                "paradigm": "Image-Only (EfficientNet-V2 Visual Backbone)",
                "metrics": metrics_img
            },
            "multimodal_fusion": {
                "paradigm": "Multimodal Fusion (EfficientNet-V2 + 38-D Features)",
                "metrics": metrics_fused
            }
        },
        "relative_improvements": {
            "mae_reduction_fused_vs_image": round(metrics_img["continuous_mae"] - metrics_fused["continuous_mae"], 3),
            "rmse_reduction_fused_vs_image": round(metrics_img["continuous_rmse"] - metrics_fused["continuous_rmse"], 3),
            "r2_gain_fused_vs_image": round(metrics_fused["r2_score"] - metrics_img["r2_score"], 4),
            "pearson_gain_fused_vs_image": round(metrics_fused["pearson_r"] - metrics_img["pearson_r"], 4),
            "accuracy_gain_fused_vs_image_pct": round(metrics_fused["ordinal_accuracy_pct"] - metrics_img["ordinal_accuracy_pct"], 2),
            "kappa_gain_fused_vs_image": round(metrics_fused["quadratic_weighted_kappa"] - metrics_img["quadratic_weighted_kappa"], 4)
        }
    }

    out_p = Path(output_report)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=4)

    # Print Formatted Table
    print("\n" + "="*85)
    print("MULTIMODAL DEFECT SEVERITY FUSION: COMPARATIVE BENCHMARK")
    print(f"Held-Out Test Set: {len(test_df)} samples | Identical Target Formulation across all models")
    print("="*85)
    print(f"{'Metric':<32} | {'Feature-Only (RF)':<18} | {'Image-Only (EffNet)':<18} | {'Multimodal Fused':<18}")
    print("-"*85)
    print(f"{'Continuous Score MAE (pts)':<32} | {metrics_rf['continuous_mae']:<18} | {metrics_img['continuous_mae']:<18} | {metrics_fused['continuous_mae']:<18}")
    print(f"{'Continuous Score RMSE (pts)':<32} | {metrics_rf['continuous_rmse']:<18} | {metrics_img['continuous_rmse']:<18} | {metrics_fused['continuous_rmse']:<18}")
    print(f"{'Coefficient of Determination (R²)':<32} | {metrics_rf['r2_score']:<18} | {metrics_img['r2_score']:<18} | {metrics_fused['r2_score']:<18}")
    print(f"{'Pearson Correlation (r)':<32} | {metrics_rf['pearson_r']:<18} | {metrics_img['pearson_r']:<18} | {metrics_fused['pearson_r']:<18}")
    print(f"{'Spearman Correlation (ρ)':<32} | {metrics_rf['spearman_rho']:<18} | {metrics_img['spearman_rho']:<18} | {metrics_fused['spearman_rho']:<18}")
    print(f"{'Ordinal Accuracy (%)':<32} | {metrics_rf['ordinal_accuracy_pct']:<18} | {metrics_img['ordinal_accuracy_pct']:<18} | {metrics_fused['ordinal_accuracy_pct']:<18}")
    print(f"{'Quadratic Weighted Kappa (κ)':<32} | {metrics_rf['quadratic_weighted_kappa']:<18} | {metrics_img['quadratic_weighted_kappa']:<18} | {metrics_fused['quadratic_weighted_kappa']:<18}")
    print(f"{'Macro F1 Score':<32} | {metrics_rf['ordinal_macro_f1']:<18} | {metrics_img['ordinal_macro_f1']:<18} | {metrics_fused['ordinal_macro_f1']:<18}")
    print(f"{'Predictive Std (σ pts)':<32} | {'N/A':<18} | {'N/A':<18} | {metrics_fused.get('mean_epistemic_uncertainty_std', 'N/A'):<18}")
    print("="*85)
    print(f"Report saved to: {out_p.resolve()}\n")

    return report_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate and compare severity models.")
    parser.add_argument("--features_csv", type=str, default="data/processed/defect_features.csv")
    parser.add_argument("--splits_dir", type=str, default="data/splits")
    parser.add_argument("--images_dir", type=str, default="data/raw/NEU-DET/IMAGES")
    parser.add_argument("--model_path", type=str, default="models/multimodal_severity_model.pt")
    parser.add_argument("--scaler_path", type=str, default="models/multimodal_feature_scaler.json")
    parser.add_argument("--rf_model_path", type=str, default="models/severity_rf.pkl")
    parser.add_argument("--output_report", type=str, default="reports/multimodal_comparison_metrics.json")
    args = parser.parse_args()

    run_evaluation(
        features_csv=args.features_csv,
        splits_dir=args.splits_dir,
        images_dir=args.images_dir,
        model_path=args.model_path,
        scaler_path=args.scaler_path,
        rf_model_path=args.rf_model_path,
        output_report=args.output_report
    )
