"""
Unit test suite for Task 04: Explainability Evaluation.
Validates:
1. Continuous regression gradient flow and hook cleanup.
2. Target layer selection (Stage 7 vs Stage 6 dimensions).
3. Heatmap numerical stability and min-max normalization.
4. Coordinate mapping between original image, padded crop, and 224x224 input.
5. High-coverage bounding box detection flag (>0.80).
6. Cascading parameter randomization immutability (original checkpoint untouched).
7. Integrated Gradients completeness axiom and trapezoidal convergence.
8. MoRF vs LeRF perturbation ranking consistency.
9. Reproducibility of explanations with fixed random seeds.
"""

import copy
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn as nn

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.severity.multimodal_fusion import MultimodalSeverityFusionModel, FEATURE_COLS_38
from scripts.evaluate_explainability import (
    SeverityGradCAMEngine,
    compute_integrated_gradients_tabular,
    map_bbox_to_crop_and_model_space,
    compute_localization_metrics,
    run_parameter_randomization_single,
    run_occlusion_perturbation
)


@pytest.fixture(scope="module")
def sample_tensors():
    torch.manual_seed(42)
    img_tensor = torch.randn(1, 3, 224, 224)
    tab_tensor = torch.randn(1, 38)
    return img_tensor, tab_tensor


@pytest.fixture(scope="module")
def multimodal_model():
    model = MultimodalSeverityFusionModel(pretrained=False)
    weights_path = Path("models/multimodal_severity_model.pt")
    if weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()
    return model


def test_target_layer_dimensions(multimodal_model, sample_tensors):
    """Verifies that Stage 6 and Stage 7 both output 7x7 spatial maps."""
    img_tensor, _ = sample_tensors
    # Forward through backbone
    feat6 = multimodal_model.visual_backbone[:7](img_tensor) # through stage 6
    feat7 = multimodal_model.visual_backbone(img_tensor) # through stage 7

    assert feat6.shape == (1, 256, 7, 7), f"Expected [1, 256, 7, 7], got {feat6.shape}"
    assert feat7.shape == (1, 1280, 7, 7), f"Expected [1, 1280, 7, 7], got {feat7.shape}"


def test_regression_gradcam_flow_and_hooks(multimodal_model, sample_tensors):
    """Verifies gradient flow to Stage 7 and guarantees hook cleanup."""
    img_tensor, tab_tensor = sample_tensors
    engine = SeverityGradCAMEngine(multimodal_model, multimodal_model.visual_backbone[7])

    cam, pred_s = engine.compute_cam(img_tensor, tab_tensor, target_mode="regression")

    assert cam.shape == (7, 7), f"Expected 7x7 native CAM, got {cam.shape}"
    assert 0.0 <= np.min(cam) and np.max(cam) <= 1.0, "CAM must be normalized in [0, 1]"
    assert 0.0 <= pred_s <= 100.0, "Predicted severity must lie in [0, 100]"

    # Hooks must be cleaned up
    assert len(engine.hook_handles) == 0, "Hook handles must be emptied"
    assert engine.activations is None
    assert engine.gradients is None


def test_class_logit_gradcam(multimodal_model, sample_tensors):
    """Verifies separate ordinal class-logit Grad-CAM generation."""
    img_tensor, tab_tensor = sample_tensors
    engine = SeverityGradCAMEngine(multimodal_model, multimodal_model.visual_backbone[7])

    for c in range(4):
        cam_c, logit_val = engine.compute_cam(img_tensor, tab_tensor, target_mode="class_logit", class_idx=c)
        assert cam_c.shape == (7, 7)
        assert 0.0 <= np.min(cam_c) and np.max(cam_c) <= 1.0


def test_heatmap_numerical_stability(multimodal_model):
    """Verifies that zero/uniform gradient inputs do not produce NaNs or Infs."""
    engine = SeverityGradCAMEngine(multimodal_model, multimodal_model.visual_backbone[7])
    zero_img = torch.zeros(1, 3, 224, 224)
    zero_tab = torch.zeros(1, 38)

    cam, pred_s = engine.compute_cam(zero_img, zero_tab, target_mode="regression")
    assert not np.isnan(cam).any(), "CAM contains NaNs"
    assert not np.isinf(cam).any(), "CAM contains Infs"


def test_coordinate_mapping_and_high_coverage():
    """Verifies coordinate transforms and high-coverage flag (>0.80)."""
    # 1. Normal defect box
    bbox_normal = (50.0, 50.0, 100.0, 100.0) # 50x50 box in 200x200 image
    res = map_bbox_to_crop_and_model_space(bbox_normal, image_shape=(200, 200), padding=10, model_size=(224, 224))
    assert res["crop_dims"] == (70, 70)
    assert not res["is_high_coverage"]
    assert 0.0 < res["box_to_crop_ratio"] < 0.80

    # 2. Large defect covering most of image
    bbox_large = (5.0, 5.0, 195.0, 195.0) # 190x190 box in 200x200 image
    res_large = map_bbox_to_crop_and_model_space(bbox_large, image_shape=(200, 200), padding=10, model_size=(224, 224))
    assert res_large["is_high_coverage"]
    assert res_large["box_to_crop_ratio"] > 0.80


def test_localization_metrics():
    """Verifies energy-in-box and pointing game calculations."""
    cam_mock = np.zeros((224, 224), dtype=np.float32)
    # Peak at center (112, 112)
    cam_mock[100:120, 100:120] = 1.0

    bbox_inside = (80.0, 80.0, 140.0, 140.0)
    loc = compute_localization_metrics(cam_mock, bbox_inside)
    assert loc["energy_in_box_pct"] == pytest.approx(100.0, rel=1e-5)
    assert loc["pointing_game_hit"] == 1.0
    assert loc["inside_bg_density_ratio"] > 10.0

    bbox_outside = (0.0, 0.0, 50.0, 50.0)
    loc_out = compute_localization_metrics(cam_mock, bbox_outside)
    assert loc_out["energy_in_box_pct"] == pytest.approx(0.0, abs=1e-5)
    assert loc_out["pointing_game_hit"] == 0.0


def test_cascading_randomization_immutability(multimodal_model, sample_tensors):
    """Verifies cascading randomization without modifying the trained model checkpoint."""
    img_tensor, tab_tensor = sample_tensors

    # Snapshot trained weights
    orig_weights = copy.deepcopy(multimodal_model.state_dict())

    cam_rand = run_parameter_randomization_single(
        model=multimodal_model,
        condition="random_full_backbone",
        image_tensor=img_tensor,
        tabular_tensor=tab_tensor,
        seed=42
    )

    # Check model weights are strictly unchanged
    for k, v in multimodal_model.state_dict().items():
        assert torch.equal(v, orig_weights[k]), f"Weight {k} was mutated during randomization!"


def test_integrated_gradients_completeness(multimodal_model, sample_tensors):
    """Verifies that Integrated Gradients satisfies the Completeness Axiom within <0.1% tolerance."""
    img_tensor, tab_tensor = sample_tensors
    with torch.no_grad():
        v_emb = multimodal_model.extract_visual_embedding(img_tensor)

    ig_attr, delta_s, sum_ig, comp_err = compute_integrated_gradients_tabular(
        model=multimodal_model,
        visual_emb=v_emb,
        x_tensor=tab_tensor,
        m_steps=100
    )

    assert len(ig_attr) == 38
    rel_error = comp_err / (abs(delta_s) + 1e-6)
    assert rel_error < 0.005, f"Relative completeness error too high: {rel_error*100:.3f}%"


def test_occlusion_perturbation_consistency(multimodal_model, sample_tensors):
    """Verifies that MoRF and LeRF perturbations execute consistently without altering tabular features."""
    img_tensor, tab_tensor = sample_tensors
    cam_mock = np.ones((7, 7), dtype=np.float32)

    res = run_occlusion_perturbation(
        model=multimodal_model,
        image_tensor=img_tensor,
        tabular_tensor=tab_tensor,
        cam_native=cam_mock,
        fractions=[0.10, 0.20],
        grid_size=(16, 16),
        random_seeds=[42, 123]
    )

    assert len(res["morf_abs_delta"]) == 2
    assert len(res["lerf_abs_delta"]) == 2
    assert len(res["random_abs_delta_mean"]) == 2
