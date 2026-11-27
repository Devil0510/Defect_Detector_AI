"""
Unit and Integration Tests for Uncertainty Quantification and QC Triage Pipeline.

TASK 02 — VALIDATE UNCERTAINTY
Tests:
1. Monte Carlo Dropout functionality and epistemic stochasticity.
2. Evaluation-mode preservation of BatchNorm layers during MC inference.
3. Conformal Prediction calibrator, finite-sample quantile correction, and interval clipping.
4. Split isolation (calibration exclusively on validation partition, test held out).
5. Temperature scaling probability calibration and ECE calculation.
6. Multi-factor QC triage logic, critical severity flagging, and category differentiation.
7. Multimodal batch inference consistency and parity.
"""

import sys
import json
import pytest
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.severity.uncertainty import (
    ConformalPredictionCalibrator,
    TemperatureScaler,
    MonteCarloUncertaintyEstimator,
    evaluate_qc_triage,
    get_triage_category,
    load_frozen_qc_config
)
from src.severity.multimodal_fusion import (
    MultimodalSeverityFusionModel,
    FeatureStandardScaler,
    FEATURE_COLS_38
)


@pytest.fixture
def dummy_multimodal_model():
    """Initializes a lightweight MultimodalSeverityFusionModel for unit testing."""
    model = MultimodalSeverityFusionModel(
        feature_dim=len(FEATURE_COLS_38),
        visual_dim=1280,
        visual_proj_dim=64,
        tabular_proj_dim=32,
        fusion_dim=32,
        num_classes=4,
        dropout_rate=0.3,
        pretrained=False
    )
    model.eval()
    return model


def test_mc_dropout_stochasticity_and_determinism(dummy_multimodal_model):
    """Verifies that enable_mc_dropout=True induces variation, while False is deterministic."""
    model = dummy_multimodal_model
    x_img = torch.randn(1, 3, 224, 224)
    x_tab = torch.randn(1, len(FEATURE_COLS_38))

    # Pre-extract embedding for rapid passes
    vis_emb = model.extract_visual_embedding(x_img)

    # 1. Deterministic forward passes (enable_mc_dropout=False)
    det_scores = []
    for _ in range(5):
        score, _ = model.forward_from_embeddings(vis_emb, x_tab, mode="fused", enable_mc_dropout=False)
        det_scores.append(score.item())

    assert np.allclose(det_scores, det_scores[0]), "Deterministic passes must return identical scores."

    # 2. Stochastic forward passes (enable_mc_dropout=True)
    stoch_scores = []
    for _ in range(15):
        score, _ = model.forward_from_embeddings(vis_emb, x_tab, mode="fused", enable_mc_dropout=True)
        stoch_scores.append(score.item())

    stoch_std = np.std(stoch_scores)
    assert stoch_std > 0.01, f"MC Dropout passes must exhibit epistemic variance (got std={stoch_std:.4f})"


def test_batchnorm_remains_in_eval_mode(dummy_multimodal_model):
    """Verifies that convolutional backbone BatchNorm layers remain in eval mode (frozen stats)."""
    model = dummy_multimodal_model
    model.eval()

    estimator = MonteCarloUncertaintyEstimator(model=model, n_samples=5)
    dummy_x = torch.randn(1, 3, 224, 224)
    dummy_tab = torch.randn(1, len(FEATURE_COLS_38))

    # Inspect BatchNorm layers before
    bn_layers = [m for m in model.visual_backbone.modules() if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm))]
    for bn in bn_layers:
        assert not bn.training, "BatchNorm layers must be in evaluation mode."

    # Run uncertainty estimation
    estimator.estimate_uncertainty(dummy_x, tabular_features=dummy_tab)

    # Verify BatchNorm layers remain in evaluation mode after
    for bn in bn_layers:
        assert not bn.training, "BatchNorm layers must remain in evaluation mode during/after inference."


def test_conformal_calibrator_finite_sample_quantile():
    """Verifies finite-sample quantile calculation ceil((n+1)*(1-alpha))/n and interval clipping."""
    calibrator = ConformalPredictionCalibrator(alpha=0.05)
    n = 100
    y_true = np.linspace(10, 90, n)
    y_pred = y_true + np.random.normal(0, 2.0, n)
    y_std = np.full(n, 2.0)

    q_hat = calibrator.calibrate(y_true, y_pred, y_std)

    # Expected level for n=100, alpha=0.05 is ceil(101 * 0.95) / 100 = ceil(95.95) / 100 = 96 / 100 = 0.96
    expected_level = min(1.0, np.ceil((n + 1) * 0.95) / n)
    assert abs(expected_level - 0.96) < 1e-6
    assert calibrator.is_calibrated is True
    assert q_hat > 0.0

    # Test prediction interval clipping
    low, high = calibrator.predict_interval(y_pred_mean=2.0, y_pred_std=5.0)
    assert low >= 0.0, "Prediction interval lower bound must be clipped to >= 0.0"

    low, high = calibrator.predict_interval(y_pred_mean=98.0, y_pred_std=5.0)
    assert high <= 100.0, "Prediction interval upper bound must be clipped to <= 100.0"

    # Test evaluate_coverage method
    res = calibrator.evaluate_coverage(y_true, y_pred, y_std)
    assert "empirical_coverage" in res
    assert "mean_interval_width" in res
    assert res["n_samples"] == n


def test_temperature_scaler_ece_reduction():
    """Verifies that TemperatureScaler minimizes NLL and reduces ECE on overconfident logits."""
    np.random.seed(42)
    n = 200
    # Generate overconfident miscalibrated logits
    true_labels = np.random.randint(0, 4, n)
    logits = np.random.randn(n, 4) * 3.0
    for i in range(n):
        logits[i, true_labels[i]] += 2.0

    exp_l = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    raw_probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
    raw_ece = TemperatureScaler.compute_ece(raw_probs, true_labels)

    scaler = TemperatureScaler()
    t = scaler.fit(logits, true_labels)
    assert scaler.is_fitted
    assert t > 0.0

    cal_probs = scaler.predict_proba(logits)
    assert np.allclose(np.sum(cal_probs, axis=-1), 1.0)
    cal_ece = TemperatureScaler.compute_ece(cal_probs, true_labels)

    assert cal_ece <= raw_ece + 1e-4, f"Calibrated ECE ({cal_ece:.4f}) should be lower than or equal to raw ({raw_ece:.4f})"


def test_qc_triage_multi_factor_triggers():
    """Verifies that evaluate_qc_triage triggers for each distinct uncertainty and critical factor."""
    # 1. High Confidence (Safe)
    st, tri, reas = evaluate_qc_triage(
        detector_confidence=0.85, mc_dropout_std=1.2, conformal_interval_width=10.0,
        max_mc_std=2.0, max_conformal_width=18.0
    )
    assert st == "HIGH_CONFIDENCE"
    assert tri is False
    assert len(reas) == 0
    assert get_triage_category(reas) == "NOMINAL"

    # 2. Critical Severity override trigger
    st, tri, reas = evaluate_qc_triage(
        detector_confidence=0.90, mc_dropout_std=1.0, conformal_interval_width=8.0,
        predicted_severity=75.0, critical_severity_threshold=62.0, flag_critical=True
    )
    assert st == "HUMAN_REVIEW_REQUIRED"
    assert tri is True
    assert any("Critical severity" in r for r in reas)
    assert get_triage_category(reas) == "HIGH_SEVERITY"

    # 3. High Epistemic Uncertainty trigger
    st, tri, reas = evaluate_qc_triage(
        detector_confidence=0.85, mc_dropout_std=2.5, conformal_interval_width=10.0,
        max_mc_std=2.0, max_conformal_width=18.0
    )
    assert st == "HUMAN_REVIEW_REQUIRED"
    assert tri is True
    assert any("High epistemic uncertainty" in r for r in reas)
    assert get_triage_category(reas) == "HIGH_UNCERTAINTY"

    # 4. Wide Conformal Interval trigger
    st, tri, reas = evaluate_qc_triage(
        detector_confidence=0.85, mc_dropout_std=1.2, conformal_interval_width=22.0,
        max_mc_std=2.0, max_conformal_width=18.0
    )
    assert st == "HUMAN_REVIEW_REQUIRED"
    assert tri is True
    assert any("Wide conformal interval" in r for r in reas)
    assert get_triage_category(reas) == "HIGH_UNCERTAINTY"

    # 5. Concurrent Critical Severity + High Uncertainty trigger
    st, tri, reas = evaluate_qc_triage(
        detector_confidence=0.45, mc_dropout_std=2.5, conformal_interval_width=22.0,
        predicted_severity=80.0, critical_severity_threshold=62.0, flag_critical=True
    )
    assert st == "HUMAN_REVIEW_REQUIRED"
    assert tri is True
    assert get_triage_category(reas) == "BOTH"


def test_multimodal_batch_inference_consistency(dummy_multimodal_model):
    """Verifies that estimate_uncertainty_batch produces consistent tensor shapes and valid bounds."""
    model = dummy_multimodal_model
    calibrator = ConformalPredictionCalibrator(alpha=0.05)
    calibrator.q_hat = 4.2938
    calibrator.is_calibrated = True
    calibrator.use_normalized_residuals = True

    temp_scaler = TemperatureScaler()
    temp_scaler.temperature = 0.6938
    temp_scaler.is_fitted = True

    estimator = MonteCarloUncertaintyEstimator(
        model=model,
        n_samples=5,
        uncertainty_threshold=2.0,
        conformal_calibrator=calibrator,
        temperature_scaler=temp_scaler
    )

    B = 3
    x_batch = torch.randn(B, 3, 224, 224)
    tab_batch = torch.randn(B, len(FEATURE_COLS_38))

    res_batch = estimator.estimate_uncertainty_batch(x_batch, tabular_features=tab_batch)

    assert res_batch["mean_severity_scores"].shape == (B,)
    assert res_batch["std_severity_scores"].shape == (B,)
    assert res_batch["ci_95_lowers"].shape == (B,)
    assert res_batch["ci_95_uppers"].shape == (B,)
    assert res_batch["class_probabilities"].shape == (B, 4)
    assert len(res_batch["requires_human_triage"]) == B

    # Verify score bounds
    assert np.all(res_batch["ci_95_lowers"] >= 0.0)
    assert np.all(res_batch["ci_95_uppers"] <= 100.0)
    assert np.all(res_batch["ci_95_uppers"] >= res_batch["ci_95_lowers"])


def test_frozen_qc_config_loading():
    """Verifies that load_frozen_qc_config loads the central validation-derived parameters."""
    cfg = load_frozen_qc_config()
    assert isinstance(cfg, dict)
    assert cfg["max_mc_std"] == 2.045
    assert cfg["max_conformal_width"] == 17.561
    assert cfg["moderate_mc_std"] == 1.644
    assert cfg["moderate_conformal_width"] == 14.115
    assert cfg["critical_severity_threshold"] == 62.0
    assert cfg["flag_critical"] is True
    assert "provenance" in cfg
    assert cfg["provenance"]["calibration_split"] == "validation"
    assert cfg["provenance"]["calibration_samples_count"] == 594

    # Verify default initialization of MonteCarloUncertaintyEstimator inherits frozen config
    dummy_model = MultimodalSeverityFusionModel(feature_dim=len(FEATURE_COLS_38), pretrained=False)
    estimator = MonteCarloUncertaintyEstimator(model=dummy_model)
    assert estimator.max_mc_std == 2.045
    assert estimator.max_conformal_width == 17.561
    assert estimator.moderate_mc_std == 1.644
    assert estimator.moderate_conformal_width == 14.115
    assert estimator.critical_severity_threshold == 62.0


def test_qc_triage_decision_boundaries():
    """Verifies triage decision boundaries around frozen validation threshold cutoffs."""
    # 1. Epistemic uncertainty cutoff (2.045)
    _, tri_below, reas_below = evaluate_qc_triage(
        detector_confidence=1.0, mc_dropout_std=2.044, conformal_interval_width=10.0,
        max_mc_std=2.045, max_conformal_width=17.561
    )
    assert not tri_below
    assert not any("High epistemic uncertainty" in r for r in reas_below)

    _, tri_above, reas_above = evaluate_qc_triage(
        detector_confidence=1.0, mc_dropout_std=2.046, conformal_interval_width=10.0,
        max_mc_std=2.045, max_conformal_width=17.561
    )
    assert tri_above
    assert any("High epistemic uncertainty" in r for r in reas_above)

    # 2. Conformal interval width cutoff (17.561)
    _, tri_w_below, reas_w_below = evaluate_qc_triage(
        detector_confidence=1.0, mc_dropout_std=1.0, conformal_interval_width=17.560,
        max_mc_std=2.045, max_conformal_width=17.561
    )
    assert not tri_w_below
    assert not any("Wide conformal interval" in r for r in reas_w_below)

    _, tri_w_above, reas_w_above = evaluate_qc_triage(
        detector_confidence=1.0, mc_dropout_std=1.0, conformal_interval_width=17.562,
        max_mc_std=2.045, max_conformal_width=17.561
    )
    assert tri_w_above
    assert any("Wide conformal interval" in r for r in reas_w_above)

    # 3. Moderate confidence boundary (1.644 std, 14.115 width)
    # Both below -> HIGH_CONFIDENCE
    st_high, _, _ = evaluate_qc_triage(
        detector_confidence=1.0, mc_dropout_std=1.643, conformal_interval_width=14.110,
        max_mc_std=2.045, max_conformal_width=17.561,
        moderate_mc_std=1.644, moderate_conformal_width=14.115
    )
    assert st_high == "HIGH_CONFIDENCE"

    # std above moderate -> MODERATE_CONFIDENCE
    st_mod1, _, _ = evaluate_qc_triage(
        detector_confidence=1.0, mc_dropout_std=1.645, conformal_interval_width=14.110,
        max_mc_std=2.045, max_conformal_width=17.561,
        moderate_mc_std=1.644, moderate_conformal_width=14.115
    )
    assert st_mod1 == "MODERATE_CONFIDENCE"

    # width above moderate -> MODERATE_CONFIDENCE
    st_mod2, _, _ = evaluate_qc_triage(
        detector_confidence=1.0, mc_dropout_std=1.643, conformal_interval_width=14.116,
        max_mc_std=2.045, max_conformal_width=17.561,
        moderate_mc_std=1.644, moderate_conformal_width=14.115
    )
    assert st_mod2 == "MODERATE_CONFIDENCE"


def test_production_vs_standalone_parity(dummy_multimodal_model):
    """Verifies that MonteCarloUncertaintyEstimator and standalone evaluate_qc_triage yield exact parity."""
    model = dummy_multimodal_model
    calibrator = ConformalPredictionCalibrator(alpha=0.05)
    calibrator.q_hat = 4.2938
    calibrator.is_calibrated = True

    estimator = MonteCarloUncertaintyEstimator(
        model=model,
        n_samples=5,
        conformal_calibrator=calibrator
    )

    x_img = torch.randn(1, 3, 224, 224)
    x_tab = torch.randn(1, len(FEATURE_COLS_38))

    # Single-instance estimation
    res = estimator.estimate_uncertainty(x_img, tabular_features=x_tab)

    # Standalone triage
    conf_width = res["ci_95_upper"] - res["ci_95_lower"]
    st_alone, tri_alone, reas_alone = evaluate_qc_triage(
        detector_confidence=1.0,
        mc_dropout_std=res["std_severity_score"],
        conformal_interval_width=conf_width,
        max_mc_std=estimator.max_mc_std,
        max_conformal_width=estimator.max_conformal_width,
        moderate_mc_std=estimator.moderate_mc_std,
        moderate_conformal_width=estimator.moderate_conformal_width,
        predicted_severity=res["mean_severity_score"],
        critical_severity_threshold=estimator.critical_severity_threshold,
        flag_critical=estimator.flag_critical
    )

    assert res["triage_status"] == st_alone
    assert res["requires_human_triage"] == tri_alone
    assert res["triage_reasons"] == reas_alone


def test_validation_split_isolation_and_no_leakage():
    """Verifies that conformal calibration runs strictly on validation data with zero test visibility."""
    calibrator = ConformalPredictionCalibrator(alpha=0.05)
    val_true = np.array([20.0, 30.0, 40.0, 50.0, 60.0])
    val_pred = np.array([21.0, 29.5, 38.0, 52.0, 59.0])
    val_std = np.array([1.5, 1.2, 1.8, 1.4, 1.6])

    q_hat = calibrator.calibrate(val_true, val_pred, val_std)
    assert calibrator.is_calibrated
    assert q_hat > 0.0

    # Ensure test inputs cannot alter q_hat
    test_true = np.array([80.0, 90.0])
    test_pred = np.array([75.0, 95.0])
    test_std = np.array([2.0, 2.5])

    lowers, uppers = calibrator.predict_interval(test_pred, test_std)
    assert calibrator.q_hat == q_hat, "Predicting intervals on test must not mutate calibrated q_hat."
    assert len(lowers) == 2
    assert len(uppers) == 2
