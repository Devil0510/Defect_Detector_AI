"""
Multimodal Defect Severity Fusion Architecture.

Combines high-resolution visual ROI representations from an EfficientNet-V2 backbone
with a 38-dimensional handcrafted morphological, intensity, and texture feature vector.

Dual-Branch Architecture:
  Image Crop (224x224x3) ──► EfficientNet-V2-S (1280-D) ──► Visual Proj (256-D) ─┐
                                                                                    ├─► Concat (384-D) ─► Fusion MLP (128-D) ─┬─► Continuous Score S in [0, 100]
  Handcrafted Vector (38-D) ──────────────────────────────► Tabular Proj (128-D) ─┘                                          └─► 4-Class Ordinal Logits

Includes strict zero-leakage feature scaling (mean/std fitted exclusively on train set)
and Monte Carlo Dropout uncertainty estimation.
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models

# Canonical 38-dimensional feature vector ordering
FEATURE_COLS_38: List[str] = [
    # 1. Bounding Box Absolute Geometry (4)
    "bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax",
    # 2. Bounding Box Normalized Spatial Bounds (4)
    "norm_xmin", "norm_ymin", "norm_xmax", "norm_ymax",
    # 3. Geometric & Morphological Descriptors (16)
    "defect_area_px", "bbox_area_px", "area_ratio", "bbox_fill_ratio",
    "perimeter", "length_px", "width_px", "aspect_ratio", "circularity",
    "compactness", "eccentricity", "orientation", "solidity", "extent",
    "equivalent_diameter", "connected_components_count",
    # 4. Intensity & Photometric Descriptors (8)
    "mean_intensity", "std_intensity", "skewness", "kurtosis",
    "min_intensity", "max_intensity", "intensity_range", "local_contrast",
    # 5. GLCM & LBP Texture Descriptors (6)
    "glcm_contrast", "glcm_correlation", "glcm_energy",
    "glcm_homogeneity", "lbp_mean", "lbp_std"
]

def prepare_38d_feature_dataframe(df: pd.DataFrame, image_shape: Tuple[int, int] = (200, 200)) -> pd.DataFrame:
    """
    Ensures all 38 documented handcrafted features exist in the DataFrame.
    Derives normalized coordinates [norm_xmin, norm_ymin, norm_xmax, norm_ymax]
    from image dimensions if not present.
    """
    df_out = df.copy()
    h, w = image_shape[:2]

    if "norm_xmin" not in df_out.columns:
        df_out["norm_xmin"] = df_out["bbox_xmin"].astype(float) / float(w)
    if "norm_ymin" not in df_out.columns:
        df_out["norm_ymin"] = df_out["bbox_ymin"].astype(float) / float(h)
    if "norm_xmax" not in df_out.columns:
        df_out["norm_xmax"] = df_out["bbox_xmax"].astype(float) / float(w)
    if "norm_ymax" not in df_out.columns:
        df_out["norm_ymax"] = df_out["bbox_ymax"].astype(float) / float(h)

    # Check for missing feature columns
    missing = [c for c in FEATURE_COLS_38 if c not in df_out.columns]
    if missing:
        raise KeyError(f"Missing required feature columns for 38-D vector: {missing}")

    return df_out


class FeatureStandardScaler:
    """
    StandardScaler for handcrafted feature vectors.
    Fits exclusively on training data to prevent data leakage across splits.
    Persists parameters in JSON format for reproducibility.
    """

    def __init__(self, feature_names: Optional[List[str]] = None):
        self.feature_names = feature_names or FEATURE_COLS_38
        self.means: Dict[str, float] = {}
        self.stds: Dict[str, float] = {}
        self.is_fitted: bool = False

    def fit(self, df: pd.DataFrame):
        """Fits scaler parameters strictly on the provided training partition."""
        df_prepared = prepare_38d_feature_dataframe(df)
        self.means = {}
        self.stds = {}
        for col in self.feature_names:
            vals = df_prepared[col].astype(float).values
            m = float(np.mean(vals))
            s = float(np.std(vals))
            self.means[col] = m
            self.stds[col] = s if s > 1e-6 else 1.0
        self.is_fitted = True

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transforms a DataFrame into a normalized numpy array of shape (N, 38)."""
        if not self.is_fitted:
            raise RuntimeError("FeatureStandardScaler must be fitted before transforming.")
        df_prepared = prepare_38d_feature_dataframe(df)
        cols_norm = []
        for col in self.feature_names:
            m = self.means[col]
            s = self.stds[col]
            vals = (df_prepared[col].astype(float).values - m) / s
            cols_norm.append(vals)
        return np.column_stack(cols_norm).astype(np.float32)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        self.fit(df)
        return self.transform(df)

    def save(self, filepath: Union[str, Path]):
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "feature_names": self.feature_names,
            "means": self.means,
            "stds": self.stds,
            "is_fitted": self.is_fitted
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "FeatureStandardScaler":
        path = Path(filepath)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        scaler = cls(feature_names=data["feature_names"])
        scaler.means = data["means"]
        scaler.stds = data["stds"]
        scaler.is_fitted = data["is_fitted"]
        return scaler


class MultimodalSeverityFusionModel(nn.Module):
    """
    Dual-branch deep neural network fusing EfficientNet-V2 image features with
    38-D tabular defect descriptors for continuous severity regression and ordinal classification.
    """

    def __init__(
        self,
        feature_dim: int = 38,
        visual_dim: int = 1280,
        visual_proj_dim: int = 256,
        tabular_proj_dim: int = 128,
        fusion_dim: int = 128,
        num_classes: int = 4,
        dropout_rate: float = 0.3,
        pretrained: bool = True
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.dropout_rate = dropout_rate

        # 1. Visual Backbone: EfficientNet-V2-S
        weights = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        base = models.efficientnet_v2_s(weights=weights)
        self.visual_backbone = base.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Visual Projection Branch
        self.visual_proj = nn.Sequential(
            nn.Linear(visual_dim, visual_proj_dim),
            nn.LayerNorm(visual_proj_dim),
            nn.GELU(),
            nn.Dropout(p=self.dropout_rate)
        )

        # 2. Handcrafted Feature Branch
        self.tabular_proj = nn.Sequential(
            nn.Linear(feature_dim, tabular_proj_dim),
            nn.LayerNorm(tabular_proj_dim),
            nn.GELU(),
            nn.Dropout(p=self.dropout_rate),
            nn.Linear(tabular_proj_dim, tabular_proj_dim),
            nn.LayerNorm(tabular_proj_dim),
            nn.GELU(),
            nn.Dropout(p=self.dropout_rate)
        )

        # 3. Multimodal Fusion Module
        joint_dim = visual_proj_dim + tabular_proj_dim
        self.fusion_mlp = nn.Sequential(
            nn.Linear(joint_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(p=self.dropout_rate),
            nn.Linear(256, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(p=self.dropout_rate)
        )

        # 4. Dual Prediction Heads
        # Head A: Continuous Severity Regression (S in [0, 100])
        self.regression_head = nn.Sequential(
            nn.Linear(fusion_dim, 1),
            nn.Sigmoid()
        )

        # Head B: Ordinal Severity Classification (4 categories)
        self.classification_head = nn.Linear(fusion_dim, num_classes)

    def extract_visual_embedding(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """Extracts the 1280-D global average pooled visual embedding from images."""
        feat_map = self.visual_backbone(image_tensor)
        pooled = self.avgpool(feat_map)
        return torch.flatten(pooled, 1)

    def forward_from_embeddings(
        self,
        visual_emb: torch.Tensor,
        tabular_features: torch.Tensor,
        mode: str = "fused",
        enable_mc_dropout: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Fast forward pass directly from pre-extracted visual embeddings and tabular features.
        Used for high-throughput training and Monte Carlo uncertainty passes.
        """
        # Apply dropout if in MC mode or training
        use_dropout = enable_mc_dropout or self.training

        # Visual branch
        v_proj = self.visual_proj[0](visual_emb)
        v_proj = self.visual_proj[1](v_proj)
        v_proj = self.visual_proj[2](v_proj)
        v_proj = nn.functional.dropout(v_proj, p=self.dropout_rate, training=use_dropout)

        # Tabular branch
        t_proj = self.tabular_proj(tabular_features)
        if use_dropout:
            t_proj = nn.functional.dropout(t_proj, p=self.dropout_rate, training=True)

        if mode == "image_only":
            t_proj = torch.zeros_like(t_proj)
        elif mode == "feature_only":
            v_proj = torch.zeros_like(v_proj)

        # Fuse
        joint = torch.cat([v_proj, t_proj], dim=-1)
        fused = self.fusion_mlp(joint)
        if use_dropout:
            fused = nn.functional.dropout(fused, p=self.dropout_rate, training=True)

        score = self.regression_head(fused).squeeze(-1) * 100.0
        logits = self.classification_head(fused)

        return score, logits

    def forward(
        self,
        image_tensor: torch.Tensor,
        tabular_features: torch.Tensor,
        mode: str = "fused",
        enable_mc_dropout: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        End-to-end forward pass from raw image crops and tabular feature vectors.
        Modes: 'fused', 'image_only', 'feature_only'
        """
        visual_emb = self.extract_visual_embedding(image_tensor)
        return self.forward_from_embeddings(
            visual_emb=visual_emb,
            tabular_features=tabular_features,
            mode=mode,
            enable_mc_dropout=enable_mc_dropout
        )
