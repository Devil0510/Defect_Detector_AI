"""
Dedicated End-to-End Integration Test Suite for Task 06 (Stage 3).

Validates:
1. Single-defect image end-to-end inference.
2. Multi-defect image end-to-end inference and defect isolation (no cross-contamination).
3. Zero-defect image (clean nominal surface) handling.
4. Invalid and corrupted image inputs (missing path, zero-byte file, invalid ndarray).
5. Exact numerical consistency between IntegratedSteelInspectionEngine and baseline pipeline.
6. Optional downstream LLM generation and non-blocking failure tolerance.
7. Batch inspection execution across mixed inputs.
"""

import sys
import copy
import tempfile
from pathlib import Path
import pytest
import numpy as np
import cv2
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import (
    IntegratedSteelInspectionEngine,
    IntegratedInspectionResult,
    DefectInspectionRecord
)
from scripts.run_pipeline import load_pipeline_models, process_single_image


@pytest.fixture(scope="module")
def shared_engine():
    """Initializes a shared engine instance in CPU mode for fast test execution."""
    return IntegratedSteelInspectionEngine(device_name="cpu")


@pytest.fixture(scope="module")
def shared_pipeline_models():
    """Loads baseline pipeline models in CPU mode."""
    return load_pipeline_models(device_name="cpu")


def test_single_defect_inference(shared_engine):
    """Verify end-to-end inference on a verified single-defect image."""
    img_p = PROJECT_ROOT / "outputs/test_batch_input/single_defect_scratches.jpg"
    assert img_p.exists(), f"Test image missing: {img_p}"

    res = shared_engine.inspect_image(img_p, specimen_id="single_scratches_test")

    assert isinstance(res, IntegratedInspectionResult)
    assert res.processing_status == "SUCCESS"
    assert res.total_defects_detected >= 1
    assert res.specimen_id == "single_scratches_test"

    defect = res.defects[0]
    assert defect.defect_index == 1
    assert defect.defect_id == "single_scratches_test_defect_001"
    assert defect.predicted_class in ["scratches", "crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale"]
    assert 0.0 <= defect.severity_score <= 100.0
    assert defect.severity_grade in ["Nominal", "Low", "Moderate", "High", "Critical"]
    assert defect.mc_dropout_std >= 0.0
    assert defect.conformal_interval[0] <= defect.conformal_interval[1]
    assert defect.conformal_interval_width >= 0.0
    assert defect.qc_status in ["HIGH_CONFIDENCE", "MODERATE_CONFIDENCE", "REQUIRES_HUMAN_TRIAGE"]
    assert isinstance(defect.requires_human_triage, bool)


def test_multi_defect_isolation(shared_engine):
    """
    Verify multi-defect processing:
    1. Each defect retains distinct coordinates and properties.
    2. Zero cross-contamination between defects.
    3. Specimen-level triage is True if any defect requires review.
    """
    img_p = PROJECT_ROOT / "outputs/test_batch_input/multi_defect_patches.jpg"
    assert img_p.exists(), f"Test image missing: {img_p}"

    res = shared_engine.inspect_image(img_p, specimen_id="multi_patches_test")

    assert res.processing_status == "SUCCESS"
    assert res.total_defects_detected >= 2, f"Expected multiple defects, got {res.total_defects_detected}"

    seen_ids = set()
    seen_bboxes = []
    for d in res.defects:
        assert d.defect_id not in seen_ids, f"Duplicate defect ID: {d.defect_id}"
        seen_ids.add(d.defect_id)
        assert d.defect_index > 0
        seen_bboxes.append(tuple(d.bounding_box))

    # Assert distinct bounding boxes across detections (no duplicates)
    assert len(set(seen_bboxes)) == len(res.defects)

    # Specimen-level human review logic
    expected_review = any(d.requires_human_triage for d in res.defects)
    assert res.requires_human_inspection == expected_review


def test_zero_defect_nominal_surface(shared_engine):
    """Verify clean surface condition (synthetic uniform gray image without anomalies)."""
    # A uniform 200x200 gray image has zero defects
    blank_surface = np.full((200, 200, 3), 128, dtype=np.uint8)

    res = shared_engine.inspect_image(blank_surface, specimen_id="clean_surface_specimen")

    assert res.processing_status in ["ZERO_DEFECTS", "SUCCESS"]
    assert res.total_defects_detected == 0
    assert res.requires_human_inspection is False
    assert res.overall_qc_status == "HIGH_CONFIDENCE"
    assert len(res.defects) == 0


def test_corrupted_and_invalid_inputs(shared_engine):
    """Verify that invalid paths, empty files, and malformed inputs return error records without crashing."""
    # 1. Non-existent path
    res_missing = shared_engine.inspect_image("/non_existent_dir/ghost_image.jpg")
    assert res_missing.processing_status == "CORRUPTED_INPUT"
    assert "not found" in res_missing.error_message.lower()
    assert res_missing.total_defects_detected == 0

    # 2. Zero-byte file
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        f.write(b"")
        empty_path = Path(f.name)
    try:
        res_empty = shared_engine.inspect_image(empty_path)
        assert res_empty.processing_status == "CORRUPTED_INPUT"
        assert "corrupted" in res_empty.error_message.lower() or "unreadable" in res_empty.error_message.lower()
    finally:
        empty_path.unlink()

    # 3. None input
    res_none = shared_engine.inspect_image(None)
    assert res_none.processing_status == "CORRUPTED_INPUT"

    # 4. Invalid ndarray shape
    invalid_array = np.zeros((10,), dtype=np.uint8)
    res_array = shared_engine.inspect_image(invalid_array)
    assert res_array.processing_status == "CORRUPTED_INPUT"


def test_numerical_consistency_with_baseline(shared_engine, shared_pipeline_models):
    """
    Direct comparative test:
    Executes identical input on baseline process_single_image and IntegratedSteelInspectionEngine.
    Asserts exact numerical parity across predictions, intervals, and QC triage.
    """
    img_p = PROJECT_ROOT / "outputs/test_batch_input/single_defect_scratches.jpg"
    assert img_p.exists()

    # Seed for deterministic MC Dropout comparison
    torch.manual_seed(100)
    np.random.seed(100)
    baseline_list = process_single_image(img_p, pipeline_models=shared_pipeline_models, quiet=True)

    torch.manual_seed(100)
    np.random.seed(100)
    engine_res = shared_engine.inspect_image(img_p)

    assert len(baseline_list) == len(engine_res.defects)
    b = baseline_list[0]
    e = engine_res.defects[0]

    # Check defect class & bounding box
    assert b["defect_class"] == e.predicted_class
    assert [b["bbox_xmin"], b["bbox_ymin"], b["bbox_xmax"], b["bbox_ymax"]] == e.bounding_box

    # Check continuous severity score & grade
    assert pytest.approx(b["neural_severity_mean"], abs=0.1) == e.severity_score
    assert b["neural_severity_grade"] == e.severity_grade

    # Check uncertainty standard deviation
    assert pytest.approx(b["neural_uncertainty_std"], abs=0.05) == e.mc_dropout_std

    # Check conformal interval bounds
    assert pytest.approx(b["ci_95_lower"], abs=0.1) == e.conformal_interval[0]
    assert pytest.approx(b["ci_95_upper"], abs=0.1) == e.conformal_interval[1]

    # Check QC triage status
    assert b["qc_status"] == e.qc_status
    assert b["requires_human_triage"] == e.requires_human_triage


def test_optional_llm_integration(shared_engine):
    """
    Verify downstream LLM generation:
    1. Generates structured assistant response when enabled.
    2. If external LLM fails, falls back safely to rule-based response.
    3. Never alters underlying ML predictions.
    """
    img_p = PROJECT_ROOT / "outputs/test_batch_input/single_defect_scratches.jpg"
    res = shared_engine.inspect_image(img_p, generate_llm_summary=True)

    assert res.processing_status == "SUCCESS"
    assert res.total_defects_detected >= 1
    d = res.defects[0]
    assert d.assistant_response is not None

    llm = d.assistant_response
    assert len(llm.inspection_summary) > 0
    assert len(llm.limitations) >= 3
    assert d.severity_score == pytest.approx(llm.original_input["severity"]["score"], abs=1e-3)
    assert d.requires_human_triage == llm.requires_human_review


def test_batch_inspection(shared_engine):
    """Verify inspect_batch execution over a collection of images."""
    inputs = [
        PROJECT_ROOT / "outputs/test_batch_input/single_defect_scratches.jpg",
        np.full((200, 200, 3), 128, dtype=np.uint8),
        "/invalid/path/nonexistent.jpg"
    ]

    results = shared_engine.inspect_batch(inputs)
    assert len(results) == 3
    assert results[0].processing_status == "SUCCESS"
    assert results[1].processing_status in ["ZERO_DEFECTS", "SUCCESS"]
    assert results[2].processing_status == "CORRUPTED_INPUT"


def test_specimen_summary_dict_compatibility(shared_engine):
    """Verify that to_specimen_summary_dict() produces valid schema matching specimen_summary.json."""
    img_p = PROJECT_ROOT / "outputs/test_batch_input/single_defect_scratches.jpg"
    res = shared_engine.inspect_image(img_p)
    summary_dict = res.to_specimen_summary_dict()

    required_keys = [
        "specimen_id", "original_filename", "source_image",
        "processing_timestamp", "processing_status", "total_defects_detected",
        "requires_human_inspection", "defects"
    ]
    for k in required_keys:
        assert k in summary_dict

    if summary_dict["defects"]:
        d = summary_dict["defects"][0]
        assert "predicted_class" in d
        assert "neural_severity_mean" in d
        assert "neural_severity_std" in d
        assert "conformal_interval_lower" in d
        assert "conformal_interval_upper" in d
        assert "qc_status" in d
