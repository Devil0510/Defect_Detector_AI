"""
Unit Tests for Multimodal Defect Severity Fusion Module.

Tests:
1. FeatureStandardScaler fit, transform, serialization, and deserialization.
2. 38-D feature preparation and coordinate normalization.
3. MultimodalSeverityFusionModel forward passes across 'fused', 'image_only', and 'feature_only' modes.
4. Monte Carlo Dropout epistemic stochasticity.
5. Saved checkpoint loading and end-to-end inference verification.
"""

import sys
import json
import pytest
import numpy as np
import pandas as pd
import torch
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.severity.multimodal_fusion import (
    MultimodalSeverityFusionModel,
    FeatureStandardScaler,
    FEATURE_COLS_38,
    prepare_38d_feature_dataframe
)

@pytest.fixture
def dummy_feature_df():
    """Generates a synthetic DataFrame with the documented 38 columns."""
    np.random.seed(42)
    n = 20
    data = {
        "xml_filename": [f"spec_{i}.xml" for i in range(n)],
        "image_filename": [f"spec_{i}.jpg" for i in range(n)],
        "defect_index": [0] * n,
        "defect_class": ["scratches"] * (n // 2) + ["patches"] * (n - n // 2),
        "bbox_xmin": np.random.uniform(0, 50, n),
        "bbox_ymin": np.random.uniform(0, 50, n),
        "bbox_xmax": np.random.uniform(100, 190, n),
        "bbox_ymax": np.random.uniform(100, 190, n),
    }
    # Add the remaining 30 feature columns
    for col in FEATURE_COLS_38:
        if col not in data and not col.startswith("norm_"):
            data[col] = np.random.uniform(1.0, 100.0, n)
    return pd.DataFrame(data)

def test_prepare_38d_features_derives_coordinates(dummy_feature_df):
    """Verifies that norm_xmin, norm_ymin, norm_xmax, norm_ymax are computed."""
    df_prep = prepare_38d_feature_dataframe(dummy_feature_df, image_shape=(200, 200))
    for col in ["norm_xmin", "norm_ymin", "norm_xmax", "norm_ymax"]:
        assert col in df_prep.columns
        assert (df_prep[col] >= 0.0).all()
        assert (df_prep[col] <= 1.0).all()

def test_feature_standard_scaler_fit_transform(dummy_feature_df, tmp_path):
    """Verifies scaler mean=0, std=1 on fitted data, and save/load integrity."""
    scaler = FeatureStandardScaler(FEATURE_COLS_38)
    X_norm = scaler.fit_transform(dummy_feature_df)

    assert X_norm.shape == (len(dummy_feature_df), len(FEATURE_COLS_38))
    # Normalized means should be approximately 0 and stds approximately 1
    assert np.allclose(np.mean(X_norm, axis=0), 0.0, atol=1e-5)
    assert np.allclose(np.std(X_norm, axis=0), 1.0, atol=1e-4)

    # Save and reload
    save_file = tmp_path / "scaler.json"
    scaler.save(save_file)
    loaded_scaler = FeatureStandardScaler.load(save_file)
    assert loaded_scaler.is_fitted
    X_reloaded = loaded_scaler.transform(dummy_feature_df)
    assert np.allclose(X_norm, X_reloaded)

def test_multimodal_model_forward_fused():
    """Verifies dual-branch fused forward pass outputs bounded score and 4-class logits."""
    model = MultimodalSeverityFusionModel(
        feature_dim=38,
        visual_dim=1280,
        visual_proj_dim=64,
        tabular_proj_dim=32,
        fusion_dim=32,
        num_classes=4,
        pretrained=False
    )
    model.eval()

    dummy_images = torch.randn(2, 3, 224, 224)
    dummy_features = torch.randn(2, 38)

    with torch.no_grad():
        score, logits = model(dummy_images, dummy_features, mode="fused", enable_mc_dropout=False)

    assert score.shape == (2,)
    assert (score >= 0.0).all() and (score <= 100.0).all()
    assert logits.shape == (2, 4)

def test_multimodal_model_modes():
    """Verifies image_only and feature_only ablation modes."""
    model = MultimodalSeverityFusionModel(
        feature_dim=38,
        visual_dim=1280,
        visual_proj_dim=64,
        tabular_proj_dim=32,
        fusion_dim=32,
        num_classes=4,
        pretrained=False
    )
    model.eval()

    dummy_images = torch.randn(2, 3, 224, 224)
    dummy_features = torch.randn(2, 38)

    with torch.no_grad():
        score_img, logits_img = model(dummy_images, dummy_features, mode="image_only")
        score_feat, logits_feat = model(dummy_images, dummy_features, mode="feature_only")

    assert score_img.shape == (2,) and logits_img.shape == (2, 4)
    assert score_feat.shape == (2,) and logits_feat.shape == (2, 4)

def test_multimodal_mc_dropout():
    """Verifies Monte Carlo Dropout introduces epistemic predictive variance."""
    model = MultimodalSeverityFusionModel(
        feature_dim=38,
        visual_dim=1280,
        visual_proj_dim=64,
        tabular_proj_dim=32,
        fusion_dim=32,
        num_classes=4,
        dropout_rate=0.5,
        pretrained=False
    )
    model.eval()

    dummy_images = torch.randn(1, 3, 224, 224)
    dummy_features = torch.randn(1, 38)

    scores = []
    for _ in range(5):
        s, _ = model(dummy_images, dummy_features, mode="fused", enable_mc_dropout=True)
        scores.append(s.item())

    # With p=0.5 dropout active, multiple stochastic passes should yield non-identical scores
    assert len(set(scores)) > 1

def test_saved_checkpoint_inference():
    """Verifies that the trained model checkpoint and scaler can be loaded and executed."""
    ckpt_path = Path("models/multimodal_severity_model.pt")
    scaler_path = Path("models/multimodal_feature_scaler.json")

    if not ckpt_path.exists() or not scaler_path.exists():
        pytest.skip("Trained checkpoint not found on disk")

    scaler = FeatureStandardScaler.load(scaler_path)
    model = MultimodalSeverityFusionModel(
        feature_dim=38,
        visual_dim=1280,
        visual_proj_dim=256,
        tabular_proj_dim=128,
        fusion_dim=128,
        num_classes=4,
        pretrained=False
    )
    model.load_state_dict(torch.load(str(ckpt_path), map_location="cpu"))
    model.eval()

    dummy_images = torch.randn(1, 3, 224, 224)
    dummy_features = torch.zeros(1, 38)

    with torch.no_grad():
        score, logits = model(dummy_images, dummy_features, mode="fused")

    assert score.shape == (1,)
    assert logits.shape == (1, 4)
    assert 0.0 <= score.item() <= 100.0
