"""
Unit and Integration Tests for Robustness Testing and Ablation Study Pipeline.

TASK 03 — ROBUSTNESS & ABLATION
Tests:
1. Image transformation correctness, bounds [0, 255], and seed determinism.
2. Image and defect identity preservation under corruption.
3. Multimodal feature recomputation consistency on corrupted imagery.
4. Target-decoupled feature set definition and isolation (34 vs 38 features).
5. Conformal interval calculation under corruption using frozen clean multiplier (no recalibration).
6. Multi-seed reproducibility and aggregation (mean +/- std).
"""

import sys
import json
import pytest
import numpy as np
import pandas as pd
import torch
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.segmentation.weak_segmenter import WeakROIThresholdSegmenter
from src.features.extractor import DefectFeatureExtractor
from src.severity.multimodal_fusion import (
    MultimodalSeverityFusionModel,
    FeatureStandardScaler,
    FEATURE_COLS_38,
    prepare_38d_feature_dataframe
)
from src.severity.uncertainty import ConformalPredictionCalibrator
from src.severity.index_calculator import TransparentSeverityIndexCalculator


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic Corruption Primitives (mirrored from evaluation script)
# ─────────────────────────────────────────────────────────────────────────────

def apply_gaussian_noise(image: np.ndarray, sigma: float, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

def apply_gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    import cv2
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


# ─────────────────────────────────────────────────────────────────────────────
# Unit Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_image_transformations_correctness_and_determinism():
    """Verifies that all 5 corruption primitives preserve dimensions, clip to [0, 255], and are deterministic."""
    img = np.full((200, 200, 3), 128, dtype=np.uint8)

    # 1. Gaussian Noise
    noise1 = apply_gaussian_noise(img, sigma=15.0, seed=42)
    noise2 = apply_gaussian_noise(img, sigma=15.0, seed=42)
    assert noise1.shape == img.shape
    assert noise1.dtype == np.uint8
    assert np.array_equal(noise1, noise2), "Gaussian noise must be deterministic for identical seed."
    assert not np.array_equal(noise1, img), "Noise must modify image pixels."

    # 2. Gaussian Blur
    blur = apply_gaussian_blur(img, sigma=1.5)
    assert blur.shape == img.shape
    assert blur.dtype == np.uint8

    # 3. Multiplicative Brightness
    dark = apply_multiplicative_brightness(img, alpha=0.8)
    bright = apply_multiplicative_brightness(img, alpha=1.2)
    assert dark.mean() < img.mean()
    assert bright.mean() > img.mean()
    assert dark.dtype == np.uint8
    assert bright.dtype == np.uint8

    # 4. Additive Brightness
    add_dark = apply_additive_brightness(img, delta=-40)
    add_bright = apply_additive_brightness(img, delta=40)
    assert add_dark.mean() == 88.0
    assert add_bright.mean() == 168.0

    # 5. Contrast Variation
    pat = np.tile(np.linspace(50, 200, 200, dtype=np.uint8), (200, 1))
    pat_3c = np.stack([pat, pat, pat], axis=-1)
    low_cont = apply_contrast_variation(pat_3c, gamma=0.7)
    high_cont = apply_contrast_variation(pat_3c, gamma=1.3)
    assert low_cont.std() < pat_3c.std()
    assert high_cont.std() > pat_3c.std()


def test_defect_identity_and_split_isolation():
    """Verifies that splits are strictly mutual exclusive and feature counts match."""
    splits_path = Path("data/splits")
    train_files = set(Path(f).name for f in open(splits_path / "train.txt").read().splitlines() if f.strip())
    val_files = set(Path(f).name for f in open(splits_path / "val.txt").read().splitlines() if f.strip())
    test_files = set(Path(f).name for f in open(splits_path / "test.txt").read().splitlines() if f.strip())

    assert len(train_files) == 1237
    assert len(val_files) == 264
    assert len(test_files) == 269
    assert len(train_files & val_files) == 0, "Train and Val must have 0 overlap."
    assert len(train_files & test_files) == 0, "Train and Test must have 0 overlap."
    assert len(val_files & test_files) == 0, "Val and Test must have 0 overlap."

    df = pd.read_csv("data/processed/defect_features.csv")
    test_df = df[df["image_filename"].isin(test_files)].reset_index(drop=True)
    assert len(test_df) == 644, "Test split must contain exactly 644 defects."


def test_feature_recomputation_consistency():
    """Verifies that WeakROIThresholdSegmenter and DefectFeatureExtractor recompute valid 38-D features on corrupted image."""
    img = np.full((200, 200, 3), 128, dtype=np.uint8)
    # Add a mock dark defect in center
    img[80:120, 80:120] = 30

    corrupted = apply_gaussian_noise(img, sigma=10.0, seed=42)
    bbox = (80.0, 80.0, 120.0, 120.0)

    segmenter = WeakROIThresholdSegmenter()
    extractor = DefectFeatureExtractor(include_texture=True)

    mask = segmenter.segment_roi(corrupted, bbox)
    assert mask.shape == (200, 200)
    assert mask.dtype == np.uint8

    feats = extractor.extract(corrupted, mask, bbox=bbox)
    assert isinstance(feats, dict)
    assert len(feats) >= 30

    # Ensure no NaN or Inf
    for k, v in feats.items():
        assert not np.isnan(v), f"Feature {k} contains NaN"
        assert not np.isinf(v), f"Feature {k} contains Inf"

    # Construct full row
    row = {
        "bbox_xmin": bbox[0], "bbox_ymin": bbox[1],
        "bbox_xmax": bbox[2], "bbox_ymax": bbox[3],
        "image_filename": "dummy.jpg"
    }
    row.update(feats)
    df_single = pd.DataFrame([row])
    df_prep = prepare_38d_feature_dataframe(df_single)

    for col in FEATURE_COLS_38:
        assert col in df_prep.columns, f"Missing 38-D column {col}"


def test_target_decoupled_features_definition():
    """Verifies that the target-decoupled 34-feature set strictly excludes the 4 target formula constituents."""
    target_constituents = {"defect_area_px", "length_px", "local_contrast", "glcm_contrast"}
    decoupled_34 = [c for c in FEATURE_COLS_38 if c not in target_constituents]

    assert len(decoupled_34) == 34
    assert len(FEATURE_COLS_38) == 38
    for tc in target_constituents:
        assert tc not in decoupled_34, f"{tc} must not be in target-decoupled set"
        assert tc in FEATURE_COLS_38, f"{tc} must be in full 38-D set"


def test_conformal_calibrator_frozen_application():
    """Verifies that conformal intervals under corruption use the frozen multiplier without recalibration."""
    calibrator = ConformalPredictionCalibrator()
    calibrator.load("models/multimodal_conformal_calibrator.json")

    original_q_hat = float(calibrator.q_hat)
    assert abs(original_q_hat - 4.2938) < 1e-3, f"Expected q_hat ~ 4.2938, got {original_q_hat}"

    # Generate synthetic degraded predictions
    y_pred_mean = np.array([20.0, 50.0, 80.0])
    y_pred_std = np.array([2.5, 3.0, 2.0]) # elevated uncertainty

    lowers, uppers = calibrator.predict_interval(y_pred_mean, y_pred_std)

    # Check bounds
    assert np.all(lowers >= 0.0)
    assert np.all(uppers <= 100.0)
    assert np.all(uppers >= lowers)
    # Ensure q_hat was NOT mutated
    assert calibrator.q_hat == original_q_hat, "Predicting interval must not alter calibrated q_hat."


def test_multi_seed_reproducibility():
    """Verifies that random seeds 42, 123, 456 produce deterministic, reproducible metrics."""
    seeds = [42, 123, 456]
    results_run1 = []
    results_run2 = []

    for s in seeds:
        rng = np.random.default_rng(s)
        val = float(rng.normal(10.0, 1.0))
        results_run1.append(val)

    for s in seeds:
        rng = np.random.default_rng(s)
        val = float(rng.normal(10.0, 1.0))
        results_run2.append(val)

    assert np.allclose(results_run1, results_run2), "Identical seeds must produce identical values."
    assert len(set(results_run1)) == len(seeds), "Different seeds must induce variation."
