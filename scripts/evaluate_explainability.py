"""
Task 04: Explainability Evaluation Pipeline
Comprehensive scientific audit of visual and tabular attributions for the
Multimodal Steel Surface Defect Severity Estimation Model.

Components:
1. Grad-CAM Engine for Continuous Severity Regression (Stage 7 primary vs Stage 6 comparative).
2. Ordinal Class-Logit Grad-CAM Explanations (Low, Moderate, High, Critical).
3. Coordinate Mapping & Bounding-Box Localization Evaluation (Energy-in-BBox, Density Ratio, Pointing Game vs Random Prior).
4. Cascading Parameter Randomization Sanity Check (Adebayo et al., 2018).
5. Input Perturbation & MoRF / LeRF Occlusion Faithfulness.
6. Axiomatic Tabular Attribution via Integrated Gradients (m=100 steps, trapezoidal integration, completeness verification).
7. Stratification by Severity, Defect Category, and Uncertainty.
8. Generation of 11 publication-grade figures (300 DPI) and 7 structured CSV/JSON data artifacts.
"""

import copy
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns
import torch
import torch.nn as nn
from torchvision import transforms

# Ensure PROJECT_DL root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.severity.multimodal_fusion import (
    MultimodalSeverityFusionModel,
    FeatureStandardScaler,
    FEATURE_COLS_38,
    prepare_38d_feature_dataframe
)
from src.severity.index_calculator import TransparentSeverityIndexCalculator
from src.severity.uncertainty import (
    MonteCarloUncertaintyEstimator,
    ConformalPredictionCalibrator,
    TemperatureScaler
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)
logger = logging.getLogger("ExplainabilityEvaluation")


# Feature Group Definitions
FEATURE_GROUPS = {
    "bbox_absolute": ["bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax"],
    "bbox_normalized": ["norm_xmin", "norm_ymin", "norm_xmax", "norm_ymax"],
    "geometry": [
        "defect_area_px", "bbox_area_px", "area_ratio", "bbox_fill_ratio",
        "perimeter", "length_px", "width_px", "aspect_ratio", "circularity",
        "compactness", "eccentricity", "orientation", "solidity", "extent",
        "equivalent_diameter", "connected_components_count"
    ],
    "intensity": [
        "mean_intensity", "std_intensity", "skewness", "kurtosis",
        "min_intensity", "max_intensity", "intensity_range", "local_contrast"
    ],
    "texture": [
        "glcm_contrast", "glcm_correlation", "glcm_energy",
        "glcm_homogeneity", "lbp_mean", "lbp_std"
    ]
}

DIRECT_TARGET_FEATURES = ["defect_area_px", "local_contrast", "circularity", "aspect_ratio"]


class SeverityGradCAMEngine:
    """
    Precision Grad-CAM Engine for Continuous Regression and Ordinal Logits.
    Supports Stage 6 and Stage 7 of EfficientNetV2-S.
    Guarantees strict hook cleanup and zero memory leakage.
    """

    def __init__(self, model: MultimodalSeverityFusionModel, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self.hook_handles = []

    def _register_hooks(self):
        self._remove_hooks()

        def fwd_hook(module, inp, out):
            self.activations = out.detach()

        def bwd_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        h1 = self.target_layer.register_forward_hook(fwd_hook)
        h2 = self.target_layer.register_full_backward_hook(bwd_hook)
        self.hook_handles = [h1, h2]

    def _remove_hooks(self):
        for h in self.hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self.hook_handles = []
        self.activations = None
        self.gradients = None

    def compute_cam(
        self,
        image_tensor: torch.Tensor,
        tabular_tensor: torch.Tensor,
        target_mode: str = "regression",
        class_idx: Optional[int] = None
    ) -> Tuple[np.ndarray, float]:
        """
        Computes the normalized Grad-CAM heatmap at native feature resolution (7x7).
        target_mode: 'regression' (S in [0, 100]) or 'class_logit' (class_idx in {0, 1, 2, 3}).
        Returns: (native_cam_7x7, predicted_value)
        """
        self.model.eval()
        self._register_hooks()
        try:
            self.model.zero_grad()
            score, logits = self.model(image_tensor, tabular_tensor, mode="fused", enable_mc_dropout=False)

            if target_mode == "regression":
                pred_val = float(score.item())
                score.backward(torch.ones_like(score), retain_graph=True)
            elif target_mode == "class_logit":
                if class_idx is None:
                    class_idx = int(torch.argmax(logits, dim=-1).item())
                pred_val = float(logits[0, class_idx].item())
                target_logit = logits[:, class_idx]
                target_logit.backward(torch.ones_like(target_logit), retain_graph=True)
            else:
                raise ValueError(f"Unknown target_mode: {target_mode}")

            if self.activations is None or self.gradients is None:
                return np.zeros((7, 7), dtype=np.float32), pred_val

            # alpha_k = GAP across spatial dimensions of gradients
            alpha = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
            weighted = torch.sum(alpha * self.activations, dim=1, keepdim=True)
            cam = torch.relu(weighted).squeeze().cpu().numpy()

            # Robust Min-Max normalization
            cam_min, cam_max = float(np.min(cam)), float(np.max(cam))
            if cam_max - cam_min > 1e-7:
                norm_cam = (cam - cam_min) / (cam_max - cam_min)
            else:
                norm_cam = np.zeros_like(cam)

            return norm_cam.astype(np.float32), pred_val
        finally:
            self._remove_hooks()


def compute_integrated_gradients_tabular(
    model: MultimodalSeverityFusionModel,
    visual_emb: torch.Tensor,
    x_tensor: torch.Tensor,
    x0_tensor: Optional[torch.Tensor] = None,
    m_steps: int = 100
) -> Tuple[np.ndarray, float, float, float]:
    """
    Computes Integrated Gradients for the 38-D tabular input w.r.t continuous severity.
    Uses trapezoidal integration rule.
    Baseline x0 defaults to zeros (exact training-set mean in standardized space).
    Returns: (ig_attributions_38, delta_score, sum_ig, completeness_error)
    """
    model.eval()
    if x0_tensor is None:
        x0_tensor = torch.zeros_like(x_tensor)

    with torch.no_grad():
        score_x, _ = model.forward_from_embeddings(visual_emb, x_tensor, mode="fused", enable_mc_dropout=False)
        score_x0, _ = model.forward_from_embeddings(visual_emb, x0_tensor, mode="fused", enable_mc_dropout=False)
        delta_score = float((score_x - score_x0).item())

    # Trapezoidal integration weights
    alphas = torch.linspace(0.0, 1.0, m_steps + 1)
    weights = torch.ones(m_steps + 1)
    weights[0] = 0.5
    weights[-1] = 0.5
    weights = (weights / m_steps).view(-1, 1, 1)

    grads = []
    for alpha in alphas:
        x_step = (x0_tensor + alpha * (x_tensor - x0_tensor)).clone().detach().requires_grad_(True)
        score, _ = model.forward_from_embeddings(visual_emb, x_step, mode="fused", enable_mc_dropout=False)
        score.backward(torch.ones_like(score))
        grads.append(x_step.grad.detach())

    grads_tensor = torch.stack(grads)
    integrated_grad = torch.sum(grads_tensor * weights, dim=0)
    ig_attributions = ((x_tensor - x0_tensor) * integrated_grad).squeeze().numpy()

    sum_ig = float(np.sum(ig_attributions))
    completeness_error = abs(sum_ig - delta_score)

    return ig_attributions, delta_score, sum_ig, completeness_error


def map_bbox_to_crop_and_model_space(
    bbox: Tuple[float, float, float, float],
    image_shape: Tuple[int, int] = (200, 200),
    padding: int = 10,
    model_size: Tuple[int, int] = (224, 224)
) -> Dict[str, Any]:
    """
    Transforms bounding box coordinates from original image space to crop and model input space.
    Computes box-to-crop area ratio and flags high-coverage uninformative crops (>0.80).
    """
    xmin, ymin, xmax, ymax = bbox
    h_img, w_img = image_shape[:2]

    # Padded crop coords clamped to image boundaries
    x1 = max(0, int(round(xmin)) - padding)
    y1 = max(0, int(round(ymin)) - padding)
    x2 = min(w_img, int(round(xmax)) + padding)
    y2 = min(h_img, int(round(ymax)) + padding)

    crop_w = max(1, x2 - x1)
    crop_h = max(1, y2 - y1)
    box_w = max(1e-4, xmax - xmin)
    box_h = max(1e-4, ymax - ymin)

    area_crop = crop_w * crop_h
    area_box = box_w * box_h
    box_to_crop_ratio = float(area_box / area_crop)

    # Relative to crop
    x_rel_min = xmin - x1
    y_rel_min = ymin - y1
    x_rel_max = xmax - x1
    y_rel_max = ymax - y1

    # In 224x224 model space
    scale_x = model_size[1] / crop_w
    scale_y = model_size[0] / crop_h

    X_min = float(np.clip(x_rel_min * scale_x, 0, model_size[1]))
    Y_min = float(np.clip(y_rel_min * scale_y, 0, model_size[0]))
    X_max = float(np.clip(x_rel_max * scale_x, 0, model_size[1]))
    Y_max = float(np.clip(y_rel_max * scale_y, 0, model_size[0]))

    return {
        "crop_coords_img": (x1, y1, x2, y2),
        "crop_dims": (crop_w, crop_h),
        "bbox_model_space": (X_min, Y_min, X_max, Y_max),
        "box_to_crop_ratio": box_to_crop_ratio,
        "is_high_coverage": box_to_crop_ratio > 0.80
    }


def compute_localization_metrics(
    cam_224: np.ndarray,
    bbox_model: Tuple[float, float, float, float]
) -> Dict[str, float]:
    """
    Computes activation energy in box vs background, inside-to-background density ratio,
    and pointing game hit.
    """
    X_min, Y_min, X_max, Y_max = bbox_model
    h, w = cam_224.shape[:2]

    in_box = np.zeros((h, w), dtype=bool)
    x1, y1 = int(round(X_min)), int(round(Y_min))
    x2, y2 = max(x1 + 1, int(round(X_max))), max(y1 + 1, int(round(Y_max)))
    in_box[y1:y2, x1:x2] = True

    e_total = float(np.sum(cam_224)) + 1e-9
    e_in = float(np.sum(cam_224[in_box]))
    e_bg = float(np.sum(cam_224[~in_box]))

    area_in = max(1, int(np.sum(in_box)))
    area_bg = max(1, int(np.sum(~in_box)))

    density_in = e_in / area_in
    density_bg = e_bg / area_bg
    density_ratio = density_in / (density_bg + 1e-9)

    # Pointing game: argmax location
    py, px = np.unravel_index(np.argmax(cam_224), cam_224.shape)
    pointing_hit = 1.0 if in_box[py, px] else 0.0

    return {
        "energy_in_box_pct": (e_in / e_total) * 100.0,
        "energy_bg_pct": (e_bg / e_total) * 100.0,
        "density_in": density_in,
        "density_bg": density_bg,
        "inside_bg_density_ratio": density_ratio,
        "pointing_game_hit": pointing_hit,
        "box_area_fraction": float(area_in / (h * w))
    }


def run_parameter_randomization_single(
    model: MultimodalSeverityFusionModel,
    condition: str,
    image_tensor: torch.Tensor,
    tabular_tensor: torch.Tensor,
    seed: int = 42
) -> np.ndarray:
    """
    Evaluates Grad-CAM under cascading parameter randomization (Adebayo et al.).
    Operates on an isolated deepcopy of the model to guarantee zero modification of checkpoints.
    """
    if condition == "trained_model":
        engine = SeverityGradCAMEngine(model, model.visual_backbone[7])
        cam, _ = engine.compute_cam(image_tensor, tabular_tensor, target_mode="regression")
        return cam

    # Clone model
    cloned_model = copy.deepcopy(model)
    cloned_model.eval()

    torch.manual_seed(seed)
    np.random.seed(seed)

    def reinit_module(m):
        for p in m.parameters():
            if p.dim() > 1:
                nn.init.kaiming_normal_(p, mode="fan_out", nonlinearity="relu")
            else:
                nn.init.constant_(p, 0.0)

    if condition == "random_regression_head":
        reinit_module(cloned_model.regression_head)
    elif condition == "random_fusion_mlp":
        reinit_module(cloned_model.regression_head)
        reinit_module(cloned_model.fusion_mlp)
    elif condition == "random_visual_proj":
        reinit_module(cloned_model.regression_head)
        reinit_module(cloned_model.fusion_mlp)
        reinit_module(cloned_model.visual_proj)
    elif condition == "random_backbone_stage7":
        reinit_module(cloned_model.regression_head)
        reinit_module(cloned_model.fusion_mlp)
        reinit_module(cloned_model.visual_proj)
        reinit_module(cloned_model.visual_backbone[7])
    elif condition == "random_full_backbone":
        reinit_module(cloned_model.regression_head)
        reinit_module(cloned_model.fusion_mlp)
        reinit_module(cloned_model.visual_proj)
        reinit_module(cloned_model.visual_backbone)
    elif condition == "random_tabular_proj_only":
        reinit_module(cloned_model.tabular_proj)
    else:
        raise ValueError(f"Unknown condition: {condition}")

    engine = SeverityGradCAMEngine(cloned_model, cloned_model.visual_backbone[7])
    cam, _ = engine.compute_cam(image_tensor, tabular_tensor, target_mode="regression")
    return cam


def run_occlusion_perturbation(
    model: MultimodalSeverityFusionModel,
    image_tensor: torch.Tensor,
    tabular_tensor: torch.Tensor,
    cam_native: np.ndarray,
    fractions: List[float] = [0.10, 0.20, 0.30, 0.40, 0.50],
    grid_size: Tuple[int, int] = (16, 16),
    random_seeds: List[int] = [42, 123, 456]
) -> Dict[str, Any]:
    """
    Evaluates MoRF (Most Relevant First), LeRF (Least Relevant First), and Random occlusion.
    Replaces top-k% patches with the local crop mean. Tabular features are kept fixed.
    """
    model.eval()
    with torch.no_grad():
        orig_score, _ = model(image_tensor, tabular_tensor, mode="fused", enable_mc_dropout=False)
        orig_s = float(orig_score.item())

    # Resize CAM to 224x224 to match input tensor
    cam_224 = cv2.resize(cam_native, (224, 224), interpolation=cv2.INTER_LINEAR)

    n_rows, n_cols = grid_size
    patch_h = 224 // n_rows
    patch_w = 224 // n_cols
    total_patches = n_rows * n_cols

    # Compute mean attribution for each patch
    patch_scores = []
    patch_coords = []
    for r in range(n_rows):
        for c in range(n_cols):
            y_start, y_end = r * patch_h, (r + 1) * patch_h
            x_start, x_end = c * patch_w, (c + 1) * patch_w
            score = float(np.mean(cam_224[y_start:y_end, x_start:x_end]))
            patch_scores.append(score)
            patch_coords.append((y_start, y_end, x_start, x_end))

    # Neutral replacement value: mean of input image crop across spatial dimensions per channel
    neutral_val = image_tensor.mean(dim=(2, 3), keepdim=True)

    # Ranking
    morf_indices = np.argsort(patch_scores)[::-1]
    lerf_indices = np.argsort(patch_scores)

    results = {
        "fractions": fractions,
        "orig_severity": orig_s,
        "morf_abs_delta": [],
        "morf_signed_delta": [],
        "lerf_abs_delta": [],
        "lerf_signed_delta": [],
        "random_abs_delta_mean": [],
        "random_abs_delta_std": [],
        "random_signed_delta_mean": [],
        "random_signed_delta_std": []
    }

    for frac in fractions:
        k = max(1, int(round(frac * total_patches)))

        # 1. MoRF
        morf_img = image_tensor.clone()
        for idx in morf_indices[:k]:
            ys, ye, xs, xe = patch_coords[idx]
            morf_img[:, :, ys:ye, xs:xe] = neutral_val
        with torch.no_grad():
            s_morf, _ = model(morf_img, tabular_tensor, mode="fused", enable_mc_dropout=False)
            val_m = float(s_morf.item())
        results["morf_abs_delta"].append(abs(val_m - orig_s))
        results["morf_signed_delta"].append(val_m - orig_s)

        # 2. LeRF
        lerf_img = image_tensor.clone()
        for idx in lerf_indices[:k]:
            ys, ye, xs, xe = patch_coords[idx]
            lerf_img[:, :, ys:ye, xs:xe] = neutral_val
        with torch.no_grad():
            s_lerf, _ = model(lerf_img, tabular_tensor, mode="fused", enable_mc_dropout=False)
            val_l = float(s_lerf.item())
        results["lerf_abs_delta"].append(abs(val_l - orig_s))
        results["lerf_signed_delta"].append(val_l - orig_s)

        # 3. Random (across seeds)
        rand_abs = []
        rand_signed = []
        for seed in random_seeds:
            np.random.seed(seed)
            rand_indices = np.random.permutation(total_patches)[:k]
            rand_img = image_tensor.clone()
            for idx in rand_indices:
                ys, ye, xs, xe = patch_coords[idx]
                rand_img[:, :, ys:ye, xs:xe] = neutral_val
            with torch.no_grad():
                s_rand, _ = model(rand_img, tabular_tensor, mode="fused", enable_mc_dropout=False)
                val_r = float(s_rand.item())
            rand_abs.append(abs(val_r - orig_s))
            rand_signed.append(val_r - orig_s)

        results["random_abs_delta_mean"].append(float(np.mean(rand_abs)))
        results["random_abs_delta_std"].append(float(np.std(rand_abs)))
        results["random_signed_delta_mean"].append(float(np.mean(rand_signed)))
        results["random_signed_delta_std"].append(float(np.std(rand_signed)))

    return results


def select_representative_samples(df_test_preds: pd.DataFrame) -> pd.DataFrame:
    """
    Selects a stratified, reproducible cohort of 36 representative case studies:
    - 24 Core Stratified Cases: 6 defect classes x 4 true severity grades.
    - 6 Failure Cases: Largest absolute regression errors / grade misclassifications.
    - 3 High Epistemic Uncertainty Cases (epistemic_std > 2.0).
    - 3 Wide Conformal Interval Cases (conformal_width > 18.0).
    """
    selected_indices = set()
    cohort_rows = []

    # 1. 24 Core Stratified Cases
    classes = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
    grades = [0, 1, 2, 3]

    for cls in classes:
        for gr in grades:
            subset = df_test_preds[(df_test_preds["defect_class"] == cls) & (df_test_preds["true_grade"] == gr)]
            if len(subset) > 0:
                # Pick median error sample for typical behavior
                subset_sorted = subset.sort_values(by="abs_error")
                med_idx = len(subset_sorted) // 2
                chosen = subset_sorted.iloc[med_idx]
                if chosen["defect_index"] not in selected_indices:
                    selected_indices.add(chosen["defect_index"])
                    row_dict = dict(chosen)
                    row_dict["sample_id"] = f"CASE_CORE_{cls[:4].upper()}_G{gr}_{chosen['defect_index']:04d}"
                    row_dict["selection_reason"] = f"Core stratified: Class={cls}, Grade={gr} (Typical)"
                    cohort_rows.append(row_dict)

    # 2. 6 Failure Cases (largest error)
    failures = df_test_preds[~df_test_preds["defect_index"].isin(selected_indices)].sort_values(by="abs_error", ascending=False)
    for i in range(min(6, len(failures))):
        chosen = failures.iloc[i]
        selected_indices.add(chosen["defect_index"])
        row_dict = dict(chosen)
        row_dict["sample_id"] = f"CASE_FAIL_{chosen['defect_class'][:4].upper()}_{chosen['defect_index']:04d}"
        row_dict["selection_reason"] = f"Failure: Abs Error={chosen['abs_error']:.2f} pts (True G{chosen['true_grade']} vs Pred G{chosen['pred_grade']})"
        cohort_rows.append(row_dict)

    # 3. 3 High Uncertainty Cases
    high_unc = df_test_preds[~df_test_preds["defect_index"].isin(selected_indices)].sort_values(by="epistemic_std", ascending=False)
    for i in range(min(3, len(high_unc))):
        chosen = high_unc.iloc[i]
        selected_indices.add(chosen["defect_index"])
        row_dict = dict(chosen)
        row_dict["sample_id"] = f"CASE_UNC_{chosen['defect_class'][:4].upper()}_{chosen['defect_index']:04d}"
        row_dict["selection_reason"] = f"High Uncertainty: MC Std={chosen['epistemic_std']:.2f} pts"
        cohort_rows.append(row_dict)

    # 4. 3 Wide Conformal Interval Cases
    wide_conf = df_test_preds[~df_test_preds["defect_index"].isin(selected_indices)].sort_values(by="conformal_width", ascending=False)
    for i in range(min(3, len(wide_conf))):
        chosen = wide_conf.iloc[i]
        selected_indices.add(chosen["defect_index"])
        row_dict = dict(chosen)
        row_dict["sample_id"] = f"CASE_CONF_{chosen['defect_class'][:4].upper()}_{chosen['defect_index']:04d}"
        row_dict["selection_reason"] = f"Wide Conformal Interval: Width={chosen['conformal_width']:.2f} pts"
        cohort_rows.append(row_dict)

    df_cohort = pd.DataFrame(cohort_rows)
    return df_cohort


# ─────────────────────────────────────────────────────────────────────────────
# Publication Visualizations (11 Required Figures)
# ─────────────────────────────────────────────────────────────────────────────

def generate_figure_01_stage_comparison(
    samples_data: List[Dict[str, Any]],
    out_path: Path
):
    """Figure 1: Stage 6 vs Stage 7 Grad-CAM comparison across defect categories."""
    fig, axes = plt.subplots(4, 5, figsize=(18, 14))

    for row_idx, data in enumerate(samples_data[:4]):
        cls = data["defect_class"]
        crop_rgb = data["crop_rgb"]
        if crop_rgb.shape[:2] != (224, 224):
            crop_rgb = cv2.resize(crop_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
        cam6_native = data["cam6_native"]
        cam6_224 = cv2.resize(cam6_native, (224, 224), interpolation=cv2.INTER_LINEAR)
        cam7_native = data["cam7_native"]
        cam7_224 = cv2.resize(cam7_native, (224, 224), interpolation=cv2.INTER_LINEAR)

        # 1. Grayscale Crop
        axes[row_idx, 0].imshow(crop_rgb)
        axes[row_idx, 0].set_title(f"Crop: {cls.title()}\nTrue S={data['true_s']:.1f}", fontsize=10, fontweight="bold")
        axes[row_idx, 0].axis("off")

        # 2. Stage 6 Native (7x7)
        im1 = axes[row_idx, 1].imshow(cam6_native, cmap="jet", vmin=0, vmax=1)
        axes[row_idx, 1].set_title(f"Stage 6 Native (7×7)\nMean={cam6_native.mean():.3f}", fontsize=10)
        axes[row_idx, 1].axis("off")

        # 3. Stage 6 Resized Overlay (224x224)
        heat6 = cv2.applyColorMap(np.uint8(255 * cam6_224), cv2.COLORMAP_JET)
        overlay6 = cv2.addWeighted(crop_rgb, 0.6, cv2.cvtColor(heat6, cv2.COLOR_BGR2RGB), 0.4, 0)
        axes[row_idx, 2].imshow(overlay6)
        axes[row_idx, 2].set_title(f"Stage 6 Overlay\nIn-Box={data['loc6']['energy_in_box_pct']:.1f}%", fontsize=10)
        axes[row_idx, 2].axis("off")

        # 4. Stage 7 Native (7x7)
        im2 = axes[row_idx, 3].imshow(cam7_native, cmap="jet", vmin=0, vmax=1)
        axes[row_idx, 3].set_title(f"Stage 7 Native (7×7)\nMean={cam7_native.mean():.3f}", fontsize=10, fontweight="bold")
        axes[row_idx, 3].axis("off")

        # 5. Stage 7 Resized Overlay (224x224)
        heat7 = cv2.applyColorMap(np.uint8(255 * cam7_224), cv2.COLORMAP_JET)
        overlay7 = cv2.addWeighted(crop_rgb, 0.6, cv2.cvtColor(heat7, cv2.COLOR_BGR2RGB), 0.4, 0)
        axes[row_idx, 4].imshow(overlay7)
        axes[row_idx, 4].set_title(f"Stage 7 Overlay [PRIMARY]\nIn-Box={data['loc7']['energy_in_box_pct']:.1f}%", fontsize=10, fontweight="bold")
        axes[row_idx, 4].axis("off")

    plt.suptitle("Figure 1: Architectural Comparison of Grad-CAM Target Layers (Stage 6 vs Stage 7)", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def generate_figure_02_coordinate_mapping(
    img_bgr: np.ndarray,
    bbox_orig: Tuple[float, float, float, float],
    mapping_info: Dict[str, Any],
    crop_rgb: np.ndarray,
    cam_224: np.ndarray,
    out_path: Path
):
    """Figure 2: Complete Coordinate Transformation and Bounding-Box Padding Pipeline."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    h_img, w_img = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # 1. Full Image with VOC bbox and Padded Crop Boundary
    ax1_img = img_rgb.copy()
    xmin, ymin, xmax, ymax = [int(round(v)) for v in bbox_orig]
    x1, y1, x2, y2 = mapping_info["crop_coords_img"]
    cv2.rectangle(ax1_img, (xmin, ymin), (xmax, ymax), (0, 120, 255), 2) # Blue: BBox
    cv2.rectangle(ax1_img, (x1, y1), (x2, y2), (255, 120, 0), 2) # Orange: Crop
    axes[0].imshow(ax1_img)
    axes[0].set_title("1. Steel Strip (200×200)\nBlue: VOC Box | Orange: Crop (pad=10)", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    # 2. Resized Crop (224x224) with Transformed Bounding Box
    if crop_rgb.shape[:2] != (224, 224):
        crop_rgb = cv2.resize(crop_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    ax2_img = crop_rgb.copy()
    Xmin, Ymin, Xmax, Ymax = [int(round(v)) for v in mapping_info["bbox_model_space"]]
    cv2.rectangle(ax2_img, (Xmin, Ymin), (Xmax, Ymax), (0, 120, 255), 2)
    axes[1].imshow(ax2_img)
    axes[1].set_title(f"2. Model Input Crop (224×224)\nBox Area Ratio = {mapping_info['box_to_crop_ratio']*100:.1f}%", fontsize=11, fontweight="bold")
    axes[1].axis("off")

    # 3. Grad-CAM Overlay on 224x224 Crop
    heat = cv2.applyColorMap(np.uint8(255 * cam_224), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(crop_rgb, 0.6, cv2.cvtColor(heat, cv2.COLOR_BGR2RGB), 0.4, 0)
    cv2.rectangle(overlay, (Xmin, Ymin), (Xmax, Ymax), (255, 255, 255), 2)
    axes[2].imshow(overlay)
    axes[2].set_title("3. Grad-CAM on Model Input (224×224)\nWhite Contour: Mapped Box", fontsize=11, fontweight="bold")
    axes[2].axis("off")

    # 4. Reprojected Heatmap onto Full 200x200 Image
    cam_crop_orig = cv2.resize(cam_224, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
    full_heat = np.zeros((h_img, w_img), dtype=np.float32)
    full_heat[y1:y2, x1:x2] = cam_crop_orig
    full_heat_color = cv2.applyColorMap(np.uint8(255 * full_heat), cv2.COLORMAP_JET)
    full_overlay = cv2.addWeighted(img_rgb, 0.6, cv2.cvtColor(full_heat_color, cv2.COLOR_BGR2RGB), 0.4, 0)
    cv2.rectangle(full_overlay, (xmin, ymin), (xmax, ymax), (255, 255, 255), 2)
    axes[3].imshow(full_overlay)
    axes[3].set_title("4. Reprojected Heatmap (200×200)\nGlobal Steel Strip Frame", fontsize=11, fontweight="bold")
    axes[3].axis("off")

    plt.suptitle("Figure 2: Coordinate Mapping, Padding Geometry, and Heatmap Projection Pipeline", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def generate_figure_03_box_coverage_pointing_game(
    df_loc: pd.DataFrame,
    out_path: Path
):
    """Figure 3: Bounding-box coverage bias, Pointing Game vs Random Prior, and Density Ratios."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Left: Distribution of Box-to-Crop area ratio
    sns.histplot(df_loc["box_to_crop_ratio"] * 100.0, bins=25, kde=True, ax=axes[0], color="#2b5c8f")
    axes[0].axvline(80.0, color="crimson", linestyle="--", linewidth=2, label="80% Cutoff (Uninformative)")
    axes[0].axvline(df_loc["box_to_crop_ratio"].mean() * 100.0, color="darkorange", linestyle="-", linewidth=2, label=f"Mean = {df_loc['box_to_crop_ratio'].mean()*100:.1f}%")
    axes[0].set_title("A. Bounding Box-to-Crop Area Ratio\n(Crop Construction Bias)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Box Area as % of Crop Area")
    axes[0].set_ylabel("Defect Count (N=644)")
    axes[0].legend(loc="upper left")

    # Middle: Pointing Game vs Random Prior
    pt_game_acc = df_loc["pointing_game_hit"].mean() * 100.0
    random_prior = df_loc["box_to_crop_ratio"].mean() * 100.0
    # Filter informative subset (<80% coverage)
    inf_subset = df_loc[~df_loc["is_high_coverage"]]
    pt_game_inf = inf_subset["pointing_game_hit"].mean() * 100.0
    random_prior_inf = inf_subset["box_to_crop_ratio"].mean() * 100.0

    bars = axes[1].bar(
        ["Random Prior\n(All 644)", "Grad-CAM Hit\n(All 644)", "Random Prior\n(Ratio<0.80)", "Grad-CAM Hit\n(Ratio<0.80)"],
        [random_prior, pt_game_acc, random_prior_inf, pt_game_inf],
        color=["#95a5a6", "#27ae60", "#bdc3c7", "#2ecc71"],
        edgecolor="black"
    )
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontweight="bold")
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("B. Pointing-Game Accuracy vs Random Prior\n(Testing Localization Above Chance)", fontsize=11, fontweight="bold")

    # Right: Inside-to-Background Density Ratio by Category
    sns.boxplot(x="defect_class", y="inside_bg_density_ratio", hue="defect_class", data=df_loc, ax=axes[2], legend=False, palette="Set2")
    axes[2].axhline(1.0, color="black", linestyle=":", linewidth=1.5, label="Uniform Diffusion (1.0)")
    axes[2].set_title("C. Inside-to-Background Density Ratio\n(Normalized by Area)", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Defect Category")
    axes[2].set_ylabel("Density Ratio (Inside / BG)")
    axes[2].tick_params(axis="x", rotation=25)
    axes[2].legend(loc="upper right")

    plt.suptitle("Figure 3: Quantitative Localization Validation and Bounding-Box Coverage Constraints", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def generate_figure_04_cascading_randomization(
    df_rand: pd.DataFrame,
    example_maps: Dict[str, np.ndarray],
    crop_rgb: np.ndarray,
    out_path: Path
):
    """Figure 4: Cascading Parameter Randomization Curves and Visual Panels (Adebayo et al., 2018)."""
    fig = plt.figure(figsize=(18, 9))
    gs = fig.add_gridspec(2, 7)

    # Top row: Visual heatmaps under cascading randomization
    ax_crop = fig.add_subplot(gs[0, 0])
    ax_crop.imshow(crop_rgb)
    ax_crop.set_title("Input Crop", fontsize=10, fontweight="bold")
    ax_crop.axis("off")

    cond_order = [
        "trained_model", "random_regression_head", "random_fusion_mlp",
        "random_visual_proj", "random_backbone_stage7", "random_full_backbone"
    ]
    cond_labels = [
        "Trained (Ref)", "Rand Reg Head", "Rand Fusion",
        "Rand Vis Proj", "Rand Stage 7", "Rand Full BB"
    ]

    for idx, (cond, label) in enumerate(zip(cond_order, cond_labels)):
        ax = fig.add_subplot(gs[0, idx + 1])
        cam = example_maps.get(cond, np.zeros((7, 7)))
        cam_224 = cv2.resize(cam, (224, 224), interpolation=cv2.INTER_LINEAR)
        ax.imshow(cam_224, cmap="jet", vmin=0, vmax=1)
        ax.set_title(f"{label}", fontsize=10, fontweight="bold")
        ax.axis("off")

    # Bottom Left: Spearman Correlation Decay Curve across conditions
    ax_spearman = fig.add_subplot(gs[1, :4])
    mean_corr = df_rand.groupby("condition")["spearman_correlation"].mean().reindex(cond_order + ["random_tabular_proj_only"])
    std_corr = df_rand.groupby("condition")["spearman_correlation"].std().reindex(cond_order + ["random_tabular_proj_only"])

    x_ticks = cond_labels + ["Rand Tabular\n(Control)"]
    ax_spearman.errorbar(range(len(x_ticks)), mean_corr, yerr=std_corr, fmt="-o", color="#c0392b", linewidth=2.5, capsize=5, label="Spearman Rank Correlation (ρ)")
    ax_spearman.axhline(0.0, color="gray", linestyle="--", linewidth=1)
    ax_spearman.set_xticks(range(len(x_ticks)))
    ax_spearman.set_xticklabels(x_ticks, rotation=25, ha="right")
    ax_spearman.set_ylabel("Spearman Correlation with Trained Map")
    ax_spearman.set_ylim(-0.5, 1.1)
    ax_spearman.set_title("A. Cascading Parameter Randomization (Faithfulness Sanity Check)", fontsize=11, fontweight="bold")
    ax_spearman.grid(True, linestyle=":", alpha=0.6)
    ax_spearman.legend(loc="upper right")

    # Bottom Right: Cosine Distance & Peak Drift
    ax_dist = fig.add_subplot(gs[1, 4:])
    mean_cos = df_rand.groupby("condition")["cosine_distance"].mean().reindex(cond_order + ["random_tabular_proj_only"])
    bars = ax_dist.bar(range(len(x_ticks)), mean_cos, color="#2980b9", edgecolor="black", alpha=0.85)
    ax_dist.set_xticks(range(len(x_ticks)))
    ax_dist.set_xticklabels(x_ticks, rotation=25, ha="right")
    ax_dist.set_ylabel("Cosine Distance (1 - CosSim)")
    ax_dist.set_title("B. Heatmap Cosine Distance from Trained Baseline", fontsize=11, fontweight="bold")
    ax_dist.grid(True, linestyle=":", alpha=0.6)

    plt.suptitle("Figure 4: Model Parameter Randomization Sanity Check (Adebayo et al., 2018 Protocol)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def generate_figure_05_morf_lerf_curves(
    df_occl: pd.DataFrame,
    out_path: Path
):
    """Figure 5: MoRF vs LeRF vs Random Perturbation Sensitivity Curves."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Group by fraction
    agg = df_occl.groupby("fraction").agg({
        "morf_abs_delta": ["mean", "std"],
        "lerf_abs_delta": ["mean", "std"],
        "random_abs_delta_mean": ["mean", "std"],
        "morf_signed_delta": ["mean", "std"],
        "lerf_signed_delta": ["mean", "std"],
        "random_signed_delta_mean": ["mean", "std"]
    })
    fracs = [f * 100 for f in agg.index]

    # Left: Absolute Severity Change |Delta S|
    axes[0].errorbar(fracs, agg[("morf_abs_delta", "mean")], yerr=agg[("morf_abs_delta", "std")], fmt="-o", color="#e74c3c", linewidth=2.5, capsize=4, label="MoRF (Most Relevant First)")
    axes[0].errorbar(fracs, agg[("lerf_abs_delta", "mean")], yerr=agg[("lerf_abs_delta", "std")], fmt="-s", color="#3498db", linewidth=2.5, capsize=4, label="LeRF (Least Relevant First)")
    axes[0].errorbar(fracs, agg[("random_abs_delta_mean", "mean")], yerr=agg[("random_abs_delta_mean", "std")], fmt="--^", color="#7f8c8d", linewidth=2, capsize=4, label="Random Occlusion (3 Seeds)")
    axes[0].set_title("A. Absolute Severity Prediction Shift (|ΔS|)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Occluded Crop Area (%)")
    axes[0].set_ylabel("Mean |ΔS| (Severity Points)")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(loc="upper left")

    # Right: Signed Severity Change (S_pert - S_orig)
    axes[1].plot(fracs, agg[("morf_signed_delta", "mean")], "-o", color="#e74c3c", linewidth=2.5, label="MoRF Signed Shift")
    axes[1].fill_between(fracs, agg[("morf_signed_delta", "mean")] - agg[("morf_signed_delta", "std")], agg[("morf_signed_delta", "mean")] + agg[("morf_signed_delta", "std")], color="#e74c3c", alpha=0.15)
    axes[1].plot(fracs, agg[("lerf_signed_delta", "mean")], "-s", color="#3498db", linewidth=2.5, label="LeRF Signed Shift")
    axes[1].fill_between(fracs, agg[("lerf_signed_delta", "mean")] - agg[("lerf_signed_delta", "std")], agg[("lerf_signed_delta", "mean")] + agg[("lerf_signed_delta", "std")], color="#3498db", alpha=0.15)
    axes[1].plot(fracs, agg[("random_signed_delta_mean", "mean")], "--^", color="#7f8c8d", linewidth=2, label="Random Signed Shift")
    axes[1].axhline(0.0, color="black", linestyle=":", linewidth=1)
    axes[1].set_title("B. Directional Severity Shift (ΔS = S_pert - S_orig)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Occluded Crop Area (%)")
    axes[1].set_ylabel("Signed ΔS (Severity Points)")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(loc="best")

    plt.suptitle("Figure 5: Input Perturbation Faithfulness (MoRF vs LeRF vs Random Baselines)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def generate_figure_06_integrated_gradients_top(
    df_ig_features: pd.DataFrame,
    out_path: Path
):
    """Figure 6: Top-15 Tabular Features by Integrated Gradients Attribution."""
    top15 = df_ig_features.sort_values(by="mean_abs_attribution", ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#c0392b" if col in DIRECT_TARGET_FEATURES else "#2980b9" for col in top15["feature_name"]]

    bars = ax.barh(top15["feature_name"], top15["mean_abs_attribution"], color=colors, edgecolor="black", alpha=0.85)

    # Custom legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#c0392b", edgecolor="black", label="Direct Target Formula Constituent (4)"),
        Patch(facecolor="#2980b9", edgecolor="black", label="Surrogate Tabular Descriptor (34)")
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=10)

    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.05, bar.get_y() + bar.get_height()/2., f"{w:.2f}", va="center", ha="left", fontsize=9, fontweight="bold")

    ax.set_xlabel("Mean Absolute Integrated Gradients Attribution (|IG|)")
    ax.set_title("Figure 6: Top-15 Most Influential Tabular Descriptors (Axiomatic Integrated Gradients)", fontsize=12, fontweight="bold")
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def generate_figure_07_feature_group_by_category(
    df_group_cat: pd.DataFrame,
    out_path: Path
):
    """Figure 7: Feature Group Attributions across Defect Categories."""
    fig, ax = plt.subplots(figsize=(12, 6))

    # Pivot table for grouped bar plot (aggregating mean across defects per class)
    pivot_df = df_group_cat.pivot_table(index="defect_class", columns="feature_group", values="mean_abs_attribution", aggfunc="mean")
    col_order = ["geometry", "intensity", "texture", "bbox_normalized", "bbox_absolute"]
    pivot_df = pivot_df[[c for c in col_order if c in pivot_df.columns]]

    palette = ["#27ae60", "#e67e22", "#8e44ad", "#3498db", "#95a5a6"]
    pivot_df.plot(kind="bar", ax=ax, color=palette, edgecolor="black", width=0.8)

    ax.set_title("Figure 7: Tabular Feature Group Attribution Distributed Across Defect Categories", fontsize=12, fontweight="bold")
    ax.set_xlabel("Defect Category")
    ax.set_ylabel("Mean Absolute Attribution Share (|IG|)")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right", fontsize=10)
    ax.legend(title="Feature Group", loc="upper right")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def generate_figure_08_uncertainty_contrast(
    df_loc: pd.DataFrame,
    out_path: Path
):
    """Figure 8: Explanation Contrasts between Low and High Uncertainty Defects."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    df_loc["uncertainty_regime"] = np.where(df_loc["epistemic_std"] > 2.0, "High Uncertainty (σ>2.0)", "Low/Normal Uncertainty")

    # A. Density Ratio vs Uncertainty
    sns.boxplot(x="uncertainty_regime", y="inside_bg_density_ratio", hue="uncertainty_regime", data=df_loc, ax=axes[0], legend=False, palette=["#27ae60", "#e74c3c"])
    axes[0].set_title("A. Inside-to-BG Density Ratio\nby Uncertainty Regime", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Density Ratio")
    axes[0].set_ylim(0, df_loc["inside_bg_density_ratio"].quantile(0.98) * 1.2)

    # B. Pointing Game Hit Rate
    pt_rate = df_loc.groupby("uncertainty_regime")["pointing_game_hit"].mean() * 100.0
    bars = axes[1].bar(pt_rate.index, pt_rate.values, color=["#27ae60", "#e74c3c"], edgecolor="black")
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontweight="bold")
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Pointing Game Accuracy (%)")
    axes[1].set_title("B. Pointing-Game Accuracy\nby Uncertainty Regime", fontsize=11, fontweight="bold")

    # C. Conformal Width vs Energy in BBox
    sns.scatterplot(x="conformal_width", y="energy_in_box_pct", hue="uncertainty_regime", data=df_loc, ax=axes[2], palette=["#27ae60", "#e74c3c"], alpha=0.7)
    axes[2].set_title("C. Conformal Interval Width vs\nHeatmap Focus inside Bounding Box", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("95% Conformal Interval Width (pts)")
    axes[2].set_ylabel("Energy inside BBox (%)")
    axes[2].legend(loc="lower left")

    plt.suptitle("Figure 8: Explanation Behavior Contrasted Across Epistemic Uncertainty and Conformal Width", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def generate_figure_09_correct_vs_incorrect(
    df_loc: pd.DataFrame,
    out_path: Path
):
    """Figure 9: Explanation Diagnostics: Correct vs Misclassified Grade Predictions."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    df_loc["grade_status"] = np.where(df_loc["true_grade"] == df_loc["pred_grade_multi"], "Correct Grade (91.9%)", "Misclassified (8.1%)")

    # A. Energy In Box
    sns.violinplot(x="grade_status", y="energy_in_box_pct", hue="grade_status", data=df_loc, ax=axes[0], legend=False, palette=["#2ecc71", "#e74c3c"])
    axes[0].set_title("A. Heatmap Energy inside Bounding Box (%)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Energy in Box (%)")

    # B. Pointing Game Hit
    pt = df_loc.groupby("grade_status")["pointing_game_hit"].mean() * 100.0
    bars = axes[1].bar(pt.index, pt.values, color=["#2ecc71", "#e74c3c"], edgecolor="black")
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontweight="bold")
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Pointing Game Hit Rate (%)")
    axes[1].set_title("B. Pointing-Game Accuracy by Status", fontsize=11, fontweight="bold")

    # C. Regression Residual vs Density Ratio
    sns.scatterplot(x="abs_error", y="inside_bg_density_ratio", hue="grade_status", data=df_loc, ax=axes[2], palette=["#2ecc71", "#e74c3c"], alpha=0.7)
    axes[2].set_title("C. Absolute Severity Residual (|S - Ŝ|) vs Density Ratio", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Absolute Severity Error (pts)")
    axes[2].set_ylabel("Inside-to-BG Density Ratio")
    axes[2].set_ylim(0, df_loc["inside_bg_density_ratio"].quantile(0.98) * 1.2)
    axes[2].legend(loc="upper right")

    plt.suptitle("Figure 9: Explanation Fidelity Diagnostics Contrasting Correct and Incorrect Severity Predictions", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def generate_figure_10_target_vs_surrogate(
    df_ig_cats: pd.DataFrame,
    out_path: Path
):
    """Figure 10: Relative Attribution Share: Direct Target Formula Constituents vs Surrogate Descriptors."""
    fig, ax = plt.subplots(figsize=(10, 6))

    categories = df_ig_cats["defect_class"].tolist()
    target_share = df_ig_cats["direct_target_share_pct"].tolist()
    surrogate_share = (100.0 - df_ig_cats["direct_target_share_pct"]).tolist()

    y_pos = np.arange(len(categories))
    p1 = ax.barh(y_pos, target_share, color="#c0392b", edgecolor="black", label="Direct Target Formula (4 Descriptors)")
    p2 = ax.barh(y_pos, surrogate_share, left=target_share, color="#2980b9", edgecolor="black", label="Surrogate Tabular Features (34 Descriptors)")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(categories, fontsize=10)
    ax.set_xlabel("Share of Total Tabular Attribution (%)")
    ax.set_title("Figure 10: Attribution Share of Direct Formula Constituents vs 34 Surrogate Features", fontsize=12, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.legend(loc="lower right")

    for i in range(len(categories)):
        ax.text(target_share[i] / 2., i, f"{target_share[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=10)

    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def generate_figure_11_case_studies_gallery(
    gallery_cases: List[Dict[str, Any]],
    out_path: Path
):
    """Figure 11: Multi-Panel Diagnostic Gallery for Representative Cases."""
    n_cases = len(gallery_cases)
    fig, axes = plt.subplots(n_cases, 7, figsize=(24, 3.5 * n_cases))

    class_names = ["Low", "Moderate", "High", "Critical"]

    for row_idx, case in enumerate(gallery_cases):
        crop_rgb = case["crop_rgb"]
        if crop_rgb.shape[:2] != (224, 224):
            crop_rgb = cv2.resize(crop_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
        cam_reg = case["cam_reg_224"]
        cams_logits = case["cams_logits_224"]
        ig_top = case["ig_top5"]

        # 1. Grayscale Crop with Bounding Box
        ax_crop = axes[row_idx, 0]
        crop_disp = crop_rgb.copy()
        Xmin, Ymin, Xmax, Ymax = [int(round(v)) for v in case["bbox_model"]]
        cv2.rectangle(crop_disp, (Xmin, Ymin), (Xmax, Ymax), (255, 0, 0), 2)
        ax_crop.imshow(crop_disp)
        ax_crop.set_title(f"Crop: {case['defect_class']}\nTrue: S={case['true_s']:.1f} (G{case['true_g']})", fontsize=9, fontweight="bold")
        ax_crop.axis("off")

        # 2. Continuous Regression Grad-CAM Overlay
        ax_reg = axes[row_idx, 1]
        heat_reg = cv2.applyColorMap(np.uint8(255 * cam_reg), cv2.COLORMAP_JET)
        overlay_reg = cv2.addWeighted(crop_rgb, 0.6, cv2.cvtColor(heat_reg, cv2.COLOR_BGR2RGB), 0.4, 0)
        ax_reg.imshow(overlay_reg)
        ax_reg.set_title(f"Regression CAM (Ŝ)\nPred: {case['pred_s']:.1f} (G{case['pred_g']})", fontsize=9, fontweight="bold")
        ax_reg.axis("off")

        # 3-6. Four Ordinal Class-Logit CAMs
        for c_idx in range(4):
            ax_c = axes[row_idx, 2 + c_idx]
            cam_c = cams_logits[c_idx]
            heat_c = cv2.applyColorMap(np.uint8(255 * cam_c), cv2.COLORMAP_JET)
            overlay_c = cv2.addWeighted(crop_rgb, 0.6, cv2.cvtColor(heat_c, cv2.COLOR_BGR2RGB), 0.4, 0)
            ax_c.imshow(overlay_c)
            ax_c.set_title(f"Logit: {class_names[c_idx]}", fontsize=9)
            ax_c.axis("off")

        # 7. Top-5 Tabular Integrated Gradients Waterfall
        ax_ig = axes[row_idx, 6]
        f_names = [f[0].replace("_px", "").replace("norm_", "") for f in ig_top]
        f_vals = [f[1] for f in ig_top]
        colors = ["#27ae60" if v > 0 else "#c0392b" for v in f_vals]
        ax_ig.barh(f_names, f_vals, color=colors, edgecolor="black", height=0.6)
        ax_ig.axvline(0, color="black", linestyle="--", linewidth=1)
        ax_ig.set_title("Top-5 Tabular IG", fontsize=9, fontweight="bold")
        ax_ig.tick_params(axis="y", labelsize=8)

    plt.suptitle("Figure 11: Multi-Panel Explainability Gallery Across Representative Steel Defect Cases", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Main Evaluation Orchestration
# ─────────────────────────────────────────────────────────────────────────────

def run_explainability_evaluation():
    config_path = PROJECT_ROOT / "configs" / "explainability_config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    out_base = PROJECT_ROOT / config["output_dir"]
    dirs = {
        "root": out_base,
        "gradcam": out_base / "gradcam_visualizations",
        "loc": out_base / "localization_analysis",
        "rand": out_base / "randomization_analysis",
        "occl": out_base / "occlusion_analysis",
        "ig": out_base / "integrated_gradients",
        "figs": out_base / "figures"
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    logger.info("Loading Multimodal Severity Fusion Model and Feature Scaler...")
    model = MultimodalSeverityFusionModel(pretrained=False).to(device)
    weights_path = PROJECT_ROOT / "models" / "multimodal_severity_model.pt"
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    scaler_path = PROJECT_ROOT / "models" / "multimodal_feature_scaler.json"
    scaler = FeatureStandardScaler.load(scaler_path)

    # Load clean test predictions from Task 03
    task03_preds_path = PROJECT_ROOT / "reports" / "task03_robustness_ablation" / "per_defect_corruption_predictions.csv"
    df_task03 = pd.read_csv(task03_preds_path)
    clean_preds = df_task03[df_task03["condition_name"] == "clean_baseline"].copy()
    clean_preds["conformal_width"] = clean_preds["conformal_upper"] - clean_preds["conformal_lower"]
    clean_preds["abs_error"] = (clean_preds["pred_severity_multi"] - clean_preds["true_severity"]).abs()

    # Load features dataset
    df_feat_raw = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "defect_features.csv")
    with open(PROJECT_ROOT / "data" / "splits" / "test.txt") as f:
        test_files = set(line.strip() for line in f if line.strip())

    df_test_feat = df_feat_raw[df_feat_raw["image_filename"].isin(test_files)].reset_index(drop=True)
    logger.info(f"Loaded {len(df_test_feat)} test defects across {len(test_files)} unique test images.")

    # Align predictions with features (exact 1-to-1 row correspondence)
    df_merged = df_test_feat.copy()
    df_merged["true_severity"] = clean_preds["true_severity"].values
    df_merged["true_grade"] = clean_preds["true_grade"].values
    df_merged["pred_severity_multi"] = clean_preds["pred_severity_multi"].values
    df_merged["pred_grade_multi"] = clean_preds["pred_grade_multi"].values
    df_merged["epistemic_std"] = clean_preds["epistemic_std"].values
    df_merged["conformal_lower"] = clean_preds["conformal_lower"].values
    df_merged["conformal_upper"] = clean_preds["conformal_upper"].values
    df_merged["conformal_width"] = clean_preds["conformal_width"].values
    df_merged["abs_error"] = clean_preds["abs_error"].values
    df_merged["global_defect_index"] = np.arange(len(df_merged))
    logger.info(f"Aligned test dataset size: {len(df_merged)} defects.")

    # Instantiate Grad-CAM Engines
    engine_stage7 = SeverityGradCAMEngine(model, model.visual_backbone[7])
    engine_stage6 = SeverityGradCAMEngine(model, model.visual_backbone[6])

    # Preprocessing transform
    norm_transform = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    loc_csv = dirs["loc"] / "localization_metrics.csv"
    per_def_csv = dirs["root"] / "per_defect_explanations.csv"
    rand_csv = dirs["rand"] / "randomization_results.csv"
    occl_csv = dirs["occl"] / "occlusion_results.csv"

    if loc_csv.exists() and per_def_csv.exists() and rand_csv.exists() and occl_csv.exists():
        logger.info("Found existing complete quantitative evaluation tables on disk. Loading cached results...")
        df_loc = pd.read_csv(loc_csv)
        df_per_def = pd.read_csv(per_def_csv)
        df_rand = pd.read_csv(rand_csv)
        df_occl = pd.read_csv(occl_csv)
        df_feat_summary = pd.read_csv(dirs["ig"] / "tabular_feature_attribution_summary.csv")
        df_group_cat = pd.read_csv(dirs["ig"] / "feature_group_attributions.csv")

        # Select representative cohort (36 case studies)
        logger.info("Selecting representative case studies and caching cohort crops...")
        df_cohort = select_representative_samples(df_loc)
        cohort_indices = set(df_cohort["defect_index"])

        cohort_samples = []
        for idx, row in df_merged.iterrows():
            if int(row["global_defect_index"]) in cohort_indices:
                img_name = row["image_filename"]
                img_p = PROJECT_ROOT / "data" / "raw" / "NEU-DET" / "IMAGES" / img_name
                img_bgr = cv2.imread(str(img_p))
                if img_bgr is None:
                    continue
                h_img, w_img = img_bgr.shape[:2]

                bbox = (float(row["bbox_xmin"]), float(row["bbox_ymin"]), float(row["bbox_xmax"]), float(row["bbox_ymax"]))
                mapping = map_bbox_to_crop_and_model_space(bbox, image_shape=(h_img, w_img), padding=10, model_size=(224, 224))

                x1, y1, x2, y2 = mapping["crop_coords_img"]
                crop_bgr = img_bgr[y1:y2, x1:x2] if (x2 - x1) >= 2 and (y2 - y1) >= 2 else img_bgr
                crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                crop_res = cv2.resize(crop_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)

                tensor_crop = norm_transform(transforms.ToTensor()(crop_res)).unsqueeze(0).to(device)
                scaled_tab = scaler.transform(pd.DataFrame([row]))
                tensor_tab = torch.tensor(scaled_tab, dtype=torch.float32).to(device)

                with torch.no_grad():
                    v_emb = model.extract_visual_embedding(tensor_crop)

                cam7_native, _ = engine_stage7.compute_cam(tensor_crop, tensor_tab, target_mode="regression")
                cam6_native, _ = engine_stage6.compute_cam(tensor_crop, tensor_tab, target_mode="regression")

                cam7_224 = cv2.resize(cam7_native, (224, 224), interpolation=cv2.INTER_LINEAR)
                cam6_224 = cv2.resize(cam6_native, (224, 224), interpolation=cv2.INTER_LINEAR)

                loc7 = compute_localization_metrics(cam7_224, mapping["bbox_model_space"])
                loc6 = compute_localization_metrics(cam6_224, mapping["bbox_model_space"])

                ig_attr, _, _, _ = compute_integrated_gradients_tabular(
                    model=model,
                    visual_emb=v_emb,
                    x_tensor=tensor_tab,
                    m_steps=config.get("integrated_gradients_steps", 100)
                )

                cohort_samples.append({
                    "index": idx,
                    "defect_index": int(row["global_defect_index"]),
                    "within_image_defect_index": int(row["defect_index"]),
                    "image_filename": img_name,
                    "defect_class": row["defect_class"],
                    "true_s": float(row["true_severity"]),
                    "true_g": int(row["true_grade"]),
                    "pred_s": float(row["pred_severity_multi"]),
                    "pred_g": int(row["pred_grade_multi"]),
                    "abs_error": float(row["abs_error"]),
                    "epistemic_std": float(row["epistemic_std"]),
                    "conformal_width": float(row["conformal_width"]),
                    "bbox": bbox,
                    "mapping": mapping,
                    "crop_rgb": crop_res,
                    "tensor_crop": tensor_crop,
                    "tensor_tab": tensor_tab,
                    "v_emb": v_emb,
                    "cam7_native": cam7_native,
                    "cam6_native": cam6_native,
                    "loc7": loc7,
                    "loc6": loc6,
                    "ig_attr": ig_attr
                })

        first_sample = cohort_samples[0]
        example_rand_maps = {}
        for cond in config["parameter_randomization_conditions"]:
            example_rand_maps[cond] = run_parameter_randomization_single(
                model, cond, first_sample["tensor_crop"], first_sample["tensor_tab"], seed=config["primary_seed"]
            )

    else:
        # Full evaluation loop on all 644 defects
        localization_rows = []
        ig_attributions_list = []
        feature_group_rows = []
        per_defect_rows = []
        cached_test_data = []

        logger.info("Computing Grad-CAM (Stage 7 & Stage 6), Localization Metrics, and Tabular Integrated Gradients on all 644 defects...")
        for idx, row in df_merged.iterrows():
            img_name = row["image_filename"]
            img_p = PROJECT_ROOT / "data" / "raw" / "NEU-DET" / "IMAGES" / img_name
            img_bgr = cv2.imread(str(img_p))
            if img_bgr is None:
                continue
            h_img, w_img = img_bgr.shape[:2]

            bbox = (float(row["bbox_xmin"]), float(row["bbox_ymin"]), float(row["bbox_xmax"]), float(row["bbox_ymax"]))
            mapping = map_bbox_to_crop_and_model_space(bbox, image_shape=(h_img, w_img), padding=10, model_size=(224, 224))

            x1, y1, x2, y2 = mapping["crop_coords_img"]
            crop_bgr = img_bgr[y1:y2, x1:x2] if (x2 - x1) >= 2 and (y2 - y1) >= 2 else img_bgr
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            crop_res = cv2.resize(crop_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)

            tensor_crop = norm_transform(transforms.ToTensor()(crop_res)).unsqueeze(0).to(device)
            scaled_tab = scaler.transform(pd.DataFrame([row]))
            tensor_tab = torch.tensor(scaled_tab, dtype=torch.float32).to(device)

            with torch.no_grad():
                v_emb = model.extract_visual_embedding(tensor_crop)

            cam7_native, pred_s = engine_stage7.compute_cam(tensor_crop, tensor_tab, target_mode="regression")
            cam6_native, _ = engine_stage6.compute_cam(tensor_crop, tensor_tab, target_mode="regression")

            cam7_224 = cv2.resize(cam7_native, (224, 224), interpolation=cv2.INTER_LINEAR)
            cam6_224 = cv2.resize(cam6_native, (224, 224), interpolation=cv2.INTER_LINEAR)

            loc7 = compute_localization_metrics(cam7_224, mapping["bbox_model_space"])
            loc6 = compute_localization_metrics(cam6_224, mapping["bbox_model_space"])

            loc_record = {
                "defect_index": int(row["global_defect_index"]),
                "within_image_defect_index": int(row["defect_index"]),
                "image_filename": img_name,
                "defect_class": row["defect_class"],
                "true_severity": float(row["true_severity"]),
                "true_grade": int(row["true_grade"]),
                "pred_severity": float(row["pred_severity_multi"]),
                "pred_grade": int(row["pred_grade_multi"]),
                "pred_grade_multi": int(row["pred_grade_multi"]),
                "epistemic_std": float(row["epistemic_std"]),
                "conformal_width": float(row["conformal_width"]),
                "abs_error": float(row["abs_error"]),
                "box_to_crop_ratio": mapping["box_to_crop_ratio"],
                "is_high_coverage": mapping["is_high_coverage"],
                "stage7_energy_in_box_pct": loc7["energy_in_box_pct"],
                "stage7_energy_bg_pct": loc7["energy_bg_pct"],
                "stage7_density_ratio": loc7["inside_bg_density_ratio"],
                "stage7_pointing_hit": loc7["pointing_game_hit"],
                "stage6_energy_in_box_pct": loc6["energy_in_box_pct"],
                "stage6_density_ratio": loc6["inside_bg_density_ratio"],
                "stage6_pointing_hit": loc6["pointing_game_hit"],
                "energy_in_box_pct": loc7["energy_in_box_pct"],
                "inside_bg_density_ratio": loc7["inside_bg_density_ratio"],
                "pointing_game_hit": loc7["pointing_game_hit"]
            }
            localization_rows.append(loc_record)

            ig_attr, delta_s, sum_ig, comp_err = compute_integrated_gradients_tabular(
                model=model,
                visual_emb=v_emb,
                x_tensor=tensor_tab,
                m_steps=config.get("integrated_gradients_steps", 100)
            )
            ig_attributions_list.append(ig_attr)

            group_attrs = {}
            for grp_name, grp_cols in FEATURE_GROUPS.items():
                grp_indices = [FEATURE_COLS_38.index(c) for c in grp_cols if c in FEATURE_COLS_38]
                grp_val = float(np.sum(np.abs(ig_attr[grp_indices])))
                group_attrs[grp_name] = grp_val
                feature_group_rows.append({
                    "defect_index": int(row["global_defect_index"]),
                    "defect_class": row["defect_class"],
                    "feature_group": grp_name,
                    "mean_abs_attribution": grp_val
                })

            target_indices = [FEATURE_COLS_38.index(c) for c in DIRECT_TARGET_FEATURES]
            target_ig_abs = float(np.sum(np.abs(ig_attr[target_indices])))
            total_ig_abs = float(np.sum(np.abs(ig_attr))) + 1e-9
            direct_target_share = (target_ig_abs / total_ig_abs) * 100.0

            per_def = dict(loc_record)
            per_def.update({
                "ig_completeness_error": comp_err,
                "direct_target_share_pct": direct_target_share,
                "total_abs_ig": total_ig_abs
            })
            per_defect_rows.append(per_def)

            cached_test_data.append({
                "index": idx,
                "defect_index": int(row["global_defect_index"]),
                "within_image_defect_index": int(row["defect_index"]),
                "image_filename": img_name,
                "defect_class": row["defect_class"],
                "true_s": float(row["true_severity"]),
                "true_g": int(row["true_grade"]),
                "pred_s": float(row["pred_severity_multi"]),
                "pred_g": int(row["pred_grade_multi"]),
                "abs_error": float(row["abs_error"]),
                "epistemic_std": float(row["epistemic_std"]),
                "conformal_width": float(row["conformal_width"]),
                "bbox": bbox,
                "mapping": mapping,
                "crop_rgb": crop_res,
                "tensor_crop": tensor_crop,
                "tensor_tab": tensor_tab,
                "v_emb": v_emb,
                "cam7_native": cam7_native,
                "cam6_native": cam6_native,
                "loc7": loc7,
                "loc6": loc6,
                "ig_attr": ig_attr
            })

        df_loc = pd.DataFrame(localization_rows)
        df_loc.to_csv(dirs["loc"] / "localization_metrics.csv", index=False)
        df_per_def = pd.DataFrame(per_defect_rows)
        df_per_def.to_csv(dirs["root"] / "per_defect_explanations.csv", index=False)

        df_ig_all = pd.DataFrame(ig_attributions_list, columns=FEATURE_COLS_38)
        df_ig_all.insert(0, "defect_index", df_loc["defect_index"])
        df_ig_all.insert(1, "defect_class", df_loc["defect_class"])
        df_ig_all.to_csv(dirs["ig"] / "integrated_gradients_attributions.csv", index=False)

        df_feat_summary = pd.DataFrame({
            "feature_name": FEATURE_COLS_38,
            "mean_attribution": df_ig_all[FEATURE_COLS_38].mean().values,
            "std_attribution": df_ig_all[FEATURE_COLS_38].std().values,
            "mean_abs_attribution": df_ig_all[FEATURE_COLS_38].abs().mean().values
        })
        df_feat_summary.to_csv(dirs["ig"] / "tabular_feature_attribution_summary.csv", index=False)
        df_group_cat = pd.DataFrame(feature_group_rows)
        df_group_cat.to_csv(dirs["ig"] / "feature_group_attributions.csv", index=False)

        df_cohort = select_representative_samples(df_loc)
        cohort_indices = set(df_cohort["defect_index"])
        cohort_samples = [d for d in cached_test_data if d["defect_index"] in cohort_indices]

        randomization_conditions = config["parameter_randomization_conditions"]
        rand_rows = []
        example_rand_maps = {}
        first_sample = cohort_samples[0]
        for case in cohort_samples:
            t_crop = case["tensor_crop"]
            t_tab = case["tensor_tab"]
            ref_cam = case["cam7_native"]
            for cond in randomization_conditions:
                rand_cam = run_parameter_randomization_single(model, cond, t_crop, t_tab, seed=config["primary_seed"])
                if case["defect_index"] == first_sample["defect_index"]:
                    example_rand_maps[cond] = rand_cam
                if np.max(rand_cam) - np.min(rand_cam) < 1e-7 or np.max(ref_cam) - np.min(ref_cam) < 1e-7:
                    rho = 0.0
                else:
                    rho, _ = stats.spearmanr(ref_cam.flatten(), rand_cam.flatten())
                    if math.isnan(rho):
                        rho = 0.0
                u = ref_cam.flatten()
                v = rand_cam.flatten()
                norm_u, norm_v = np.linalg.norm(u), np.linalg.norm(v)
                cos_dist = float(1.0 - (np.dot(u, v) / (norm_u * norm_v))) if norm_u > 1e-7 and norm_v > 1e-7 else 1.0
                rand_rows.append({
                    "defect_index": case["defect_index"],
                    "defect_class": case["defect_class"],
                    "condition": cond,
                    "spearman_correlation": float(rho),
                    "cosine_distance": float(cos_dist)
                })

        df_rand = pd.DataFrame(rand_rows)
        df_rand.to_csv(dirs["rand"] / "randomization_results.csv", index=False)

        occlusion_fractions = config["occlusion_fractions"]
        occl_rows = []
        for case in cohort_samples:
            occl_res = run_occlusion_perturbation(
                model=model,
                image_tensor=case["tensor_crop"],
                tabular_tensor=case["tensor_tab"],
                cam_native=case["cam7_native"],
                fractions=occlusion_fractions,
                grid_size=tuple(config["occlusion_patch_grid"]),
                random_seeds=config["random_seeds"]
            )
            for i, frac in enumerate(occlusion_fractions):
                occl_rows.append({
                    "defect_index": case["defect_index"],
                    "defect_class": case["defect_class"],
                    "fraction": frac,
                    "morf_abs_delta": occl_res["morf_abs_delta"][i],
                    "morf_signed_delta": occl_res["morf_signed_delta"][i],
                    "lerf_abs_delta": occl_res["lerf_abs_delta"][i],
                    "lerf_signed_delta": occl_res["lerf_signed_delta"][i],
                    "random_abs_delta_mean": occl_res["random_abs_delta_mean"][i],
                    "random_abs_delta_std": occl_res["random_abs_delta_std"][i],
                    "random_signed_delta_mean": occl_res["random_signed_delta_mean"][i],
                    "random_signed_delta_std": occl_res["random_signed_delta_std"][i]
                })

        df_occl = pd.DataFrame(occl_rows)
        df_occl.to_csv(dirs["occl"] / "occlusion_results.csv", index=False)

    # ─────────────────────────────────────────────────────────────────────────
    # Secondary Classification Grad-CAM Explanations (Ordinal Logits)
    # ─────────────────────────────────────────────────────────────────────────
    logger.info("Computing Ordinal Class-Logit Grad-CAMs for representative case studies...")
    gallery_cases = []
    for case in cohort_samples:
        t_crop = case["tensor_crop"]
        t_tab = case["tensor_tab"]

        # Regression cam (224)
        cam_reg_224 = cv2.resize(case["cam7_native"], (224, 224), interpolation=cv2.INTER_LINEAR)

        # 4 Class-logit cams (224)
        cams_logits_224 = []
        for c in range(4):
            cam_c_nat, _ = engine_stage7.compute_cam(t_crop, t_tab, target_mode="class_logit", class_idx=c)
            cam_c_224 = cv2.resize(cam_c_nat, (224, 224), interpolation=cv2.INTER_LINEAR)
            cams_logits_224.append(cam_c_224)

        # Top 5 tabular attributions
        ig_raw = case["ig_attr"]
        top_indices = np.argsort(np.abs(ig_raw))[::-1][:5]
        ig_top5 = [(FEATURE_COLS_38[i], float(ig_raw[i])) for i in top_indices]

        gallery_cases.append({
            "sample_id": f"CASE_{case['defect_class'][:4].upper()}_{case['defect_index']:04d}",
            "defect_class": case["defect_class"],
            "true_s": case["true_s"],
            "true_g": case["true_g"],
            "pred_s": case["pred_s"],
            "pred_g": case["pred_g"],
            "bbox_model": case["mapping"]["bbox_model_space"],
            "crop_rgb": case["crop_rgb"],
            "cam_reg_224": cam_reg_224,
            "cams_logits_224": cams_logits_224,
            "ig_top5": ig_top5
        })

    # ─────────────────────────────────────────────────────────────────────────
    # Generating All 11 Publication Figures (300 DPI)
    # ─────────────────────────────────────────────────────────────────────────
    logger.info("Generating all 11 publication-grade figures (300 DPI)...")

    # Figure 1: Stage 6 vs Stage 7
    generate_figure_01_stage_comparison(cohort_samples, dirs["figs"] / "figure_01_stage6_vs_stage7_comparison.png")

    # Figure 2: Coordinate Mapping
    sample_ex = cohort_samples[0]
    img_bgr_ex = cv2.imread(str(PROJECT_ROOT / "data" / "raw" / "NEU-DET" / "IMAGES" / sample_ex["image_filename"]))
    cam_ex_224 = cv2.resize(sample_ex["cam7_native"], (224, 224), interpolation=cv2.INTER_LINEAR)
    generate_figure_02_coordinate_mapping(
        img_bgr_ex, sample_ex["bbox"], sample_ex["mapping"], sample_ex["crop_rgb"], cam_ex_224,
        dirs["figs"] / "figure_02_coordinate_mapping_and_padding.png"
    )

    # Figure 3: Box Coverage and Pointing Game
    generate_figure_03_box_coverage_pointing_game(df_loc, dirs["figs"] / "figure_03_box_coverage_and_pointing_game.png")

    # Figure 4: Cascading Parameter Randomization
    generate_figure_04_cascading_randomization(
        df_rand, example_rand_maps, first_sample["crop_rgb"],
        dirs["figs"] / "figure_04_cascading_parameter_randomization.png"
    )

    # Figure 5: MoRF vs LeRF Occlusion Curves
    generate_figure_05_morf_lerf_curves(df_occl, dirs["figs"] / "figure_05_morf_lerf_occlusion_curves.png")

    # Figure 6: Top-15 Tabular Integrated Gradients
    generate_figure_06_integrated_gradients_top(df_feat_summary, dirs["figs"] / "figure_06_tabular_integrated_gradients_top_features.png")

    # Figure 7: Feature Group Attribution by Category
    generate_figure_07_feature_group_by_category(df_group_cat, dirs["figs"] / "figure_07_feature_group_attribution_by_category.png")

    # Figure 8: Uncertainty Contrast
    generate_figure_08_uncertainty_contrast(df_loc, dirs["figs"] / "figure_08_uncertainty_explanation_contrast.png")

    # Figure 9: Correct vs Incorrect Diagnostics
    generate_figure_09_correct_vs_incorrect(df_loc, dirs["figs"] / "figure_09_correct_vs_incorrect_diagnostics.png")

    # Figure 10: Target Formula vs Surrogate Share
    df_cat_share = df_per_def.groupby("defect_class")["direct_target_share_pct"].mean().reset_index()
    generate_figure_10_target_vs_surrogate(df_cat_share, dirs["figs"] / "figure_10_target_formula_vs_surrogate_attribution.png")

    # Figure 11: Case Studies Gallery (Top 6 representative cases)
    generate_figure_11_case_studies_gallery(gallery_cases[:6], dirs["figs"] / "figure_11_multimodal_case_studies_gallery.png")

    # Also save individual multi-panel plots for all cohort cases
    for case_data in gallery_cases:
        fig_case, axes_case = plt.subplots(1, 6, figsize=(22, 4))
        crop_disp = case_data["crop_rgb"].copy()
        if crop_disp.shape[:2] != (224, 224):
            crop_disp = cv2.resize(crop_disp, (224, 224), interpolation=cv2.INTER_LINEAR)
        Xmin, Ymin, Xmax, Ymax = [int(round(v)) for v in case_data["bbox_model"]]
        cv2.rectangle(crop_disp, (Xmin, Ymin), (Xmax, Ymax), (255, 0, 0), 2)
        axes_case[0].imshow(crop_disp)
        axes_case[0].set_title(f"Crop: {case_data['defect_class']}\nTrue S={case_data['true_s']:.1f}", fontsize=10, fontweight="bold")
        axes_case[0].axis("off")

        heat_reg = cv2.applyColorMap(np.uint8(255 * case_data["cam_reg_224"]), cv2.COLORMAP_JET)
        axes_case[1].imshow(cv2.addWeighted(crop_disp, 0.6, cv2.cvtColor(heat_reg, cv2.COLOR_BGR2RGB), 0.4, 0))
        axes_case[1].set_title(f"Regression Ŝ={case_data['pred_s']:.1f}", fontsize=10, fontweight="bold")
        axes_case[1].axis("off")

        c_names = ["Low", "Moderate", "High", "Critical"]
        for c in range(4):
            heat_c = cv2.applyColorMap(np.uint8(255 * case_data["cams_logits_224"][c]), cv2.COLORMAP_JET)
            axes_case[2 + c].imshow(cv2.addWeighted(crop_disp, 0.6, cv2.cvtColor(heat_c, cv2.COLOR_BGR2RGB), 0.4, 0))
            axes_case[2 + c].set_title(f"Logit: {c_names[c]}", fontsize=10)
            axes_case[2 + c].axis("off")

        plt.suptitle(f"{case_data['sample_id']} Multi-Head Attribution Diagnostic", fontsize=12, fontweight="bold")
        plt.tight_layout()
        case_out = dirs["gradcam"] / f"{case_data['sample_id']}_diagnostic.png"
        plt.savefig(case_out, dpi=200, bbox_inches="tight")
        plt.close()

    # ─────────────────────────────────────────────────────────────────────────
    # Summary JSON Metrics
    # ─────────────────────────────────────────────────────────────────────────
    summary_metrics = {
        "task": "Task 04 — Explainability Evaluation",
        "total_test_defects_evaluated": len(df_loc),
        "total_unique_test_images": len(test_files),
        "primary_target_layer": "visual_backbone.7",
        "comparative_target_layer": "visual_backbone.6",
        "pointing_game": {
            "all_defects_accuracy_pct": float(df_loc["pointing_game_hit"].mean() * 100.0),
            "random_prior_baseline_pct": float(df_loc["box_to_crop_ratio"].mean() * 100.0),
            "delta_over_random_prior_pct": float((df_loc["pointing_game_hit"].mean() - df_loc["box_to_crop_ratio"].mean()) * 100.0),
            "informative_subset_accuracy_pct": float(df_loc[~df_loc["is_high_coverage"]]["pointing_game_hit"].mean() * 100.0),
            "informative_random_prior_pct": float(df_loc[~df_loc["is_high_coverage"]]["box_to_crop_ratio"].mean() * 100.0)
        },
        "localization_energy": {
            "mean_energy_in_box_pct": float(df_loc["stage7_energy_in_box_pct"].mean()),
            "std_energy_in_box_pct": float(df_loc["stage7_energy_in_box_pct"].std()),
            "mean_inside_bg_density_ratio": float(df_loc["stage7_density_ratio"].mean()),
            "median_inside_bg_density_ratio": float(df_loc["stage7_density_ratio"].median()),
            "high_coverage_crop_count": int(df_loc["is_high_coverage"].sum()),
            "high_coverage_crop_pct": float(df_loc["is_high_coverage"].mean() * 100.0)
        },
        "cascading_parameter_randomization": {
            "trained_model_spearman": float(df_rand[df_rand["condition"] == "trained_model"]["spearman_correlation"].mean()),
            "random_regression_head_spearman": float(df_rand[df_rand["condition"] == "random_regression_head"]["spearman_correlation"].mean()),
            "random_fusion_mlp_spearman": float(df_rand[df_rand["condition"] == "random_fusion_mlp"]["spearman_correlation"].mean()),
            "random_visual_proj_spearman": float(df_rand[df_rand["condition"] == "random_visual_proj"]["spearman_correlation"].mean()),
            "random_backbone_stage7_spearman": float(df_rand[df_rand["condition"] == "random_backbone_stage7"]["spearman_correlation"].mean()),
            "random_full_backbone_spearman": float(df_rand[df_rand["condition"] == "random_full_backbone"]["spearman_correlation"].mean()),
            "random_tabular_proj_only_spearman": float(df_rand[df_rand["condition"] == "random_tabular_proj_only"]["spearman_correlation"].mean())
        },
        "occlusion_faithfulness": {
            "morf_aupc_abs": float(df_occl.groupby("fraction")["morf_abs_delta"].mean().mean()),
            "lerf_aupc_abs": float(df_occl.groupby("fraction")["lerf_abs_delta"].mean().mean()),
            "random_aupc_abs": float(df_occl.groupby("fraction")["random_abs_delta_mean"].mean().mean()),
            "morf_sensitivity_advantage_ratio": float(
                df_occl.groupby("fraction")["morf_abs_delta"].mean().mean() /
                (df_occl.groupby("fraction")["lerf_abs_delta"].mean().mean() + 1e-9)
            )
        },
        "integrated_gradients_tabular": {
            "mean_completeness_error": float(df_per_def["ig_completeness_error"].mean()),
            "max_completeness_error": float(df_per_def["ig_completeness_error"].max()),
            "relative_completeness_error_pct": float(
                (df_per_def["ig_completeness_error"] / (df_per_def["total_abs_ig"] + 1e-9)).mean() * 100.0
            ),
            "direct_target_share_mean_pct": float(df_per_def["direct_target_share_pct"].mean()),
            "surrogate_features_share_mean_pct": float(100.0 - df_per_def["direct_target_share_pct"].mean())
        }
    }

    summary_json_path = dirs["root"] / "explainability_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_metrics, f, indent=4)
    logger.info(f"Saved explainability summary JSON to {summary_json_path}")

    # Create ZIP archive for Google Drive upload
    zip_path = dirs["root"] / "task04_review_bundle.zip"
    import zipfile
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        # Add all 11 figures
        for fig_f in (dirs["figs"]).glob("*.png"):
            zipf.write(fig_f, arcname=f"figures/{fig_f.name}")
        # Add summary JSON & config
        zipf.write(summary_json_path, arcname="explainability_summary.json")
        zipf.write(config_path, arcname="explainability_config.json")
        # Add key CSVs
        for csv_f in dirs["root"].glob("*.csv"):
            zipf.write(csv_f, arcname=csv_f.name)
        for sub_csv in dirs["root"].glob("*/*.csv"):
            zipf.write(sub_csv, arcname=f"tables/{sub_csv.name}")

    logger.info(f"Successfully packaged Task 04 review bundle into: {zip_path}")
    print("\nTask 04 Explainability Evaluation completed successfully!")
    print(f"Summary JSON: {summary_json_path}")
    print(f"ZIP Bundle: {zip_path}")


if __name__ == "__main__":
    run_explainability_evaluation()
