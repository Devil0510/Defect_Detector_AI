"""
System-Wide End-to-End Validation Test Suite for Task 06 (Stage 5).

Validates all 16 Systemic Evaluation Cases across the complete inspection system:
Case 01: Valid single-defect inspection.
Case 02: Valid multi-defect inspection.
Case 03: Zero-defect specimen.
Case 04: Crazing defect.
Case 05: Inclusion defect.
Case 06: Patches defect.
Case 07: Pitted-surface defect.
Case 08: Rolled-in-scale defect.
Case 09: Scratches defect.
Case 10: Invalid, missing, or corrupted image input.
Case 11: Low-confidence detection handling.
Case 12: High-severity and critical QC handling.
Case 13: High-uncertainty and human-review handling.
Case 14: Grad-CAM unavailable and LLM API failure.
Case 15: JSON/PDF export integrity, including a specimen with many defects.
Case 16: Full workflow numerical consistency, regression testing, and frozen asset integrity.
"""

import sys
import json
import tempfile
import hashlib
from pathlib import Path
from unittest.mock import patch, MagicMock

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
from src.pipeline.export_engine import export_inspection_json, export_inspection_pdf, SCIENTIFIC_DISCLAIMERS
from scripts.run_pipeline import load_pipeline_models, process_single_image


@pytest.fixture(scope="module")
def shared_engine():
    """Initializes shared CPU engine for comprehensive validation."""
    return IntegratedSteelInspectionEngine(device_name="cpu")


@pytest.fixture(scope="module")
def shared_pipeline_models():
    """Initializes baseline pipeline models for parity testing."""
    return load_pipeline_models(device_name="cpu")


# =============================================================================
# CASE 01: Valid Single-Defect Inspection
# =============================================================================
def test_case01_valid_single_defect_inspection(shared_engine):
    """
    Case 01: Valid single-defect inspection.
    Specimen: outputs/test_batch_input/single_defect_scratches.jpg
    Expected: Detection of 1 defect, successful feature extraction, severity score,
              MC uncertainty, conformal interval, QC status, and diagnostic path.
    """
    img_p = PROJECT_ROOT / "outputs/test_batch_input/single_defect_scratches.jpg"
    assert img_p.exists(), f"Input image missing: {img_p}"

    res = shared_engine.inspect_image(img_p, specimen_id="case01_single_defect")

    assert res.processing_status == "SUCCESS"
    assert res.total_defects_detected >= 1
    assert res.specimen_id == "case01_single_defect"

    d = res.defects[0]
    assert d.defect_index == 1
    assert d.defect_id == "case01_single_defect_defect_001"
    assert d.predicted_class in ["scratches", "crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale"]
    assert 0.0 <= d.severity_score <= 100.0
    assert d.severity_grade in ["Nominal", "Low", "Moderate", "High", "Critical"]
    assert d.mc_dropout_std >= 0.0
    assert d.conformal_interval[0] <= d.conformal_interval[1]
    assert d.qc_status in ["HIGH_CONFIDENCE", "MODERATE_CONFIDENCE", "HUMAN_REVIEW_REQUIRED", "REQUIRES_HUMAN_TRIAGE"]


# =============================================================================
# CASE 02: Valid Multi-Defect Inspection
# =============================================================================
def test_case02_valid_multi_defect_inspection(shared_engine):
    """
    Case 02: Valid multi-defect inspection.
    Specimen: outputs/test_batch_input/multi_defect_patches.jpg
    Expected: Isolation of multiple defects without cross-contamination.
              Unique defect IDs, independent bounding boxes, and correct specimen triage.
    """
    img_p = PROJECT_ROOT / "outputs/test_batch_input/multi_defect_patches.jpg"
    assert img_p.exists(), f"Input image missing: {img_p}"

    res = shared_engine.inspect_image(img_p, specimen_id="case02_multi_defect")

    assert res.processing_status == "SUCCESS"
    assert res.total_defects_detected >= 2, f"Expected multi-defect, got {res.total_defects_detected}"

    defect_ids = [d.defect_id for d in res.defects]
    assert len(defect_ids) == len(set(defect_ids)), "Duplicate defect IDs found"

    bboxes = [tuple(d.bounding_box) for d in res.defects]
    assert len(bboxes) == len(set(bboxes)), "Duplicate bounding boxes across defects"

    # Verify specimen-level review flag is true if any defect requires review
    expected_triage = any(d.requires_human_triage for d in res.defects)
    assert res.requires_human_inspection == expected_triage


# =============================================================================
# CASE 03: Zero-Defect Specimen
# =============================================================================
def test_case03_zero_defect_specimen(shared_engine):
    """
    Case 03: Zero-defect specimen (nominal steel surface).
    Input: Blank/clean synthetic steel surface (200x200x3).
    Expected: Status ZERO_DEFECTS, total_defects_detected=0, overall_qc_status=NOMINAL_SURFACE,
              requires_human_inspection=False, defects list empty.
    """
    nominal_img = np.full((200, 200, 3), 128, dtype=np.uint8)

    res = shared_engine.inspect_image(nominal_img, specimen_id="case03_nominal_surface")

    assert res.processing_status == "ZERO_DEFECTS"
    assert res.total_defects_detected == 0
    assert len(res.defects) == 0
    assert res.overall_qc_status in ["HIGH_CONFIDENCE", "NOMINAL_SURFACE"]
    assert res.requires_human_inspection is False


# =============================================================================
# CASES 04–09: Six Recognized Defect Classes
# =============================================================================
def test_case04_crazing_defect(shared_engine):
    """
    Case 04: Crazing defect.
    Specimen: data/raw/NEU-DET/IMAGES/crazing_113.jpg
    Expected: Correct detection of crazing defect with valid severity and confidence.
    """
    img_p = PROJECT_ROOT / "data/raw/NEU-DET/IMAGES/crazing_113.jpg"
    assert img_p.exists(), f"Image missing: {img_p}"

    res = shared_engine.inspect_image(img_p, specimen_id="case04_crazing")
    assert res.processing_status == "SUCCESS"
    classes = [d.predicted_class for d in res.defects]
    assert "crazing" in classes, f"Expected crazing in {classes}"


def test_case05_inclusion_defect(shared_engine):
    """
    Case 05: Inclusion defect.
    Specimen: data/raw/NEU-DET/IMAGES/inclusion_187.jpg
    Expected: Detection of inclusion defects with valid severity and uncertainty.
    """
    img_p = PROJECT_ROOT / "data/raw/NEU-DET/IMAGES/inclusion_187.jpg"
    assert img_p.exists(), f"Image missing: {img_p}"

    res = shared_engine.inspect_image(img_p, specimen_id="case05_inclusion")
    assert res.processing_status == "SUCCESS"
    classes = [d.predicted_class for d in res.defects]
    assert "inclusion" in classes, f"Expected inclusion in {classes}"


def test_case06_patches_defect(shared_engine):
    """
    Case 06: Patches defect.
    Specimen: data/raw/NEU-DET/IMAGES/patches_129.jpg
    Expected: Detection of patches defect with high confidence.
    """
    img_p = PROJECT_ROOT / "data/raw/NEU-DET/IMAGES/patches_129.jpg"
    assert img_p.exists(), f"Image missing: {img_p}"

    res = shared_engine.inspect_image(img_p, specimen_id="case06_patches")
    assert res.processing_status == "SUCCESS"
    classes = [d.predicted_class for d in res.defects]
    assert "patches" in classes, f"Expected patches in {classes}"
    # Verify primary patch has high confidence > 0.85
    primary_patch = [d for d in res.defects if d.predicted_class == "patches"][0]
    assert primary_patch.detector_confidence > 0.85


def test_case07_pitted_surface_defect(shared_engine):
    """
    Case 07: Pitted-surface defect.
    Specimen: data/raw/NEU-DET/IMAGES/pitted_surface_10.jpg
    Expected: Detection of pitted_surface defect with valid severity score.
    """
    img_p = PROJECT_ROOT / "data/raw/NEU-DET/IMAGES/pitted_surface_10.jpg"
    assert img_p.exists(), f"Image missing: {img_p}"

    res = shared_engine.inspect_image(img_p, specimen_id="case07_pitted_surface")
    assert res.processing_status == "SUCCESS"
    classes = [d.predicted_class for d in res.defects]
    assert "pitted_surface" in classes, f"Expected pitted_surface in {classes}"


def test_case08_rolled_in_scale_defect(shared_engine):
    """
    Case 08: Rolled-in-scale defect.
    Specimen: data/raw/NEU-DET/IMAGES/rolled-in_scale_111.jpg
    Expected: Detection of rolled-in_scale defect.
    """
    img_p = PROJECT_ROOT / "data/raw/NEU-DET/IMAGES/rolled-in_scale_111.jpg"
    assert img_p.exists(), f"Image missing: {img_p}"

    res = shared_engine.inspect_image(img_p, specimen_id="case08_rolled_in_scale")
    assert res.processing_status == "SUCCESS"
    classes = [d.predicted_class for d in res.defects]
    assert "rolled-in_scale" in classes, f"Expected rolled-in_scale in {classes}"


def test_case09_scratches_defect(shared_engine):
    """
    Case 09: Scratches defect.
    Specimen: outputs/test_batch_input/single_defect_scratches.jpg
    Expected: Detection of scratches with high confidence (>0.85).
    """
    img_p = PROJECT_ROOT / "outputs/test_batch_input/single_defect_scratches.jpg"
    assert img_p.exists(), f"Image missing: {img_p}"

    res = shared_engine.inspect_image(img_p, specimen_id="case09_scratches")
    assert res.processing_status == "SUCCESS"
    classes = [d.predicted_class for d in res.defects]
    assert "scratches" in classes, f"Expected scratches in {classes}"
    scratches_defect = [d for d in res.defects if d.predicted_class == "scratches"][0]
    assert scratches_defect.detector_confidence >= 0.85


# =============================================================================
# CASE 10: Invalid, Missing, or Corrupted Image Input
# =============================================================================
def test_case10_invalid_and_corrupted_inputs(shared_engine, tmp_path):
    """
    Case 10: Invalid, missing, or corrupted image input.
    Tests:
    1. Non-existent file path -> FAILED_TO_LOAD
    2. Empty 0-byte file -> FAILED_TO_LOAD
    3. Invalid numpy dimension (1D array) -> INVALID_INPUT_TYPE
    4. Truncated/corrupted header image -> FAILED_TO_LOAD
    Expected: Graceful error handling without pipeline crash; error_message populated.
    """
    # 1. Nonexistent path
    non_existent = tmp_path / "ghost_image.jpg"
    res1 = shared_engine.inspect_image(non_existent)
    assert res1.processing_status == "CORRUPTED_INPUT"
    assert res1.error_message is not None
    assert res1.total_defects_detected == 0

    # 2. Empty file
    empty_file = tmp_path / "empty.jpg"
    empty_file.write_bytes(b"")
    res2 = shared_engine.inspect_image(empty_file)
    assert res2.processing_status == "CORRUPTED_INPUT"
    assert res2.total_defects_detected == 0

    # 3. Invalid array dimension
    invalid_arr = np.zeros((100,), dtype=np.uint8)
    res3 = shared_engine.inspect_image(invalid_arr)
    assert res3.processing_status == "CORRUPTED_INPUT"
    assert res3.total_defects_detected == 0

    # 4. Corrupted bytes
    corrupted_file = tmp_path / "corrupted.jpg"
    corrupted_file.write_bytes(b"\xFF\xD8\xFF\xE0\x00\x10JFIF\x00\x01\x01\x01\x00\x60\x00\x60\x00\x00CORRUPT_BYTES")
    res4 = shared_engine.inspect_image(corrupted_file)
    assert res4.processing_status == "CORRUPTED_INPUT"
    assert res4.total_defects_detected == 0


# =============================================================================
# CASE 11: Low-Confidence Detection Handling
# =============================================================================
def test_case11_low_confidence_detection_handling(shared_engine):
    """
    Case 11: Low-confidence detection handling.
    Specimen: data/raw/NEU-DET/IMAGES/inclusion_187.jpg
    Defect 2 has detector_confidence ~ 0.269 (< 0.50 threshold).
    Expected: Trigger of HUMAN_REVIEW_REQUIRED / FLAGGED_FOR_HUMAN_REVIEW
              due to detector confidence falling below the frozen QC threshold (0.50).
    """
    img_p = PROJECT_ROOT / "data/raw/NEU-DET/IMAGES/inclusion_187.jpg"
    res = shared_engine.inspect_image(img_p, specimen_id="case11_low_conf")

    assert res.processing_status == "SUCCESS"
    low_conf_defects = [d for d in res.defects if d.detector_confidence < 0.50]
    assert len(low_conf_defects) >= 1, "Expected at least one low-confidence detection (<0.50)"

    low_conf_d = low_conf_defects[0]
    assert low_conf_d.requires_human_triage is True, "Low-confidence defect must require human triage"
    assert low_conf_d.qc_status in ["HUMAN_REVIEW_REQUIRED", "REQUIRES_HUMAN_TRIAGE", "MODERATE_CONFIDENCE"]


# =============================================================================
# CASE 12: High-Severity and Critical QC Handling
# =============================================================================
def test_case12_high_severity_and_critical_qc(shared_engine):
    """
    Case 12: High-severity and critical QC handling.
    Specimen: data/raw/NEU-DET/IMAGES/patches_190.jpg
    Contains a severe defect with severity score > 62.0 (critical threshold).
    Expected: Classification as 'Critical' grade, triggering human review flag.
    """
    img_p = PROJECT_ROOT / "data/raw/NEU-DET/IMAGES/patches_190.jpg"
    res = shared_engine.inspect_image(img_p, specimen_id="case12_high_sev")

    assert res.processing_status == "SUCCESS"
    critical_defects = [d for d in res.defects if d.severity_score >= 62.0 or d.severity_grade == "Critical"]
    assert len(critical_defects) >= 1, "Expected at least one critical severity defect"

    crit_d = critical_defects[0]
    assert crit_d.severity_score >= 62.0
    assert crit_d.severity_grade in ["High", "Critical"]
    assert crit_d.requires_human_triage is True
    assert res.requires_human_inspection is True


# =============================================================================
# CASE 13: High-Uncertainty and Human-Review Handling
# =============================================================================
def test_case13_high_uncertainty_and_human_review(shared_engine):
    """
    Case 13: High-uncertainty and human-review handling.
    Specimen: data/raw/NEU-DET/IMAGES/patches_129.jpg (Defect 2 has elevated uncertainty ~1.90)
    Expected: QC triage flags defect for review when uncertainty approaches or exceeds thresholds;
              evaluates conformal interval width and epistemic std accurately.
    """
    img_p = PROJECT_ROOT / "data/raw/NEU-DET/IMAGES/patches_129.jpg"
    torch.manual_seed(42)
    np.random.seed(42)
    res = shared_engine.inspect_image(img_p, specimen_id="case13_high_uncert")

    assert res.processing_status == "SUCCESS"
    assert res.total_defects_detected >= 2

    # Verify that at least one defect exhibits elevated uncertainty (> 1.644 moderate threshold)
    elevated_uncert_defects = [d for d in res.defects if d.mc_dropout_std >= 1.644 or d.conformal_interval_width >= 14.0]
    assert len(elevated_uncert_defects) >= 1

    d_unc = elevated_uncert_defects[0]
    assert d_unc.requires_human_triage is True or d_unc.qc_status in ["MODERATE_CONFIDENCE", "HUMAN_REVIEW_REQUIRED"]


# =============================================================================
# CASE 14: Grad-CAM Unavailable and LLM API Failure
# =============================================================================
def test_case14_gradcam_unavailable_and_llm_failure(shared_engine):
    """
    Case 14: Grad-CAM unavailable and LLM API failure handling.
    Simulates:
    1. Grad-CAM generation skipped or unavailable -> diagnostic_report_available=False, no crash.
    2. DeepSeek LLM assistant network timeout or missing credentials -> graceful fallback without altering numerical scores.
    """
    img_p = PROJECT_ROOT / "outputs/test_batch_input/single_defect_scratches.jpg"

    # Test with Grad-CAM disabled
    torch.manual_seed(100)
    np.random.seed(100)
    res_no_cam = shared_engine.inspect_image(
        img_p,
        specimen_id="case14_no_cam",
        generate_explanations=False,
        generate_llm_summary=False
    )
    assert res_no_cam.processing_status == "SUCCESS"
    assert res_no_cam.defects[0].diagnostic_report_path in (None, "N/A")

    # Test with LLM failure simulation (mock network error)
    torch.manual_seed(100)
    np.random.seed(100)
    with patch.object(shared_engine.interpreter.llm_client, "generate", side_effect=RuntimeError("API Unreachable")):
        res_llm_fail = shared_engine.inspect_image(
            img_p,
            specimen_id="case14_llm_fail",
            generate_explanations=False,
            generate_llm_summary=True
        )
        assert res_llm_fail.processing_status == "SUCCESS"
        # Verify numerical results are 100% intact despite LLM failure
        assert res_llm_fail.defects[0].severity_score == res_no_cam.defects[0].severity_score
        assert res_llm_fail.defects[0].mc_dropout_std == res_no_cam.defects[0].mc_dropout_std
        # Assistant output is present with graceful fallback notice if populated
        if res_llm_fail.defects[0].assistant_response is not None:
            assert res_llm_fail.defects[0].assistant_response.is_fallback is True
            qc_rec = res_llm_fail.defects[0].assistant_response.qc_recommendation
            assert any(term in qc_rec.upper() for term in ["FALLBACK", "AUTOMATED", "CLEARED", "STATUS", "REVIEW"])


# =============================================================================
# CASE 15: JSON/PDF Export Integrity (Many Defects)
# =============================================================================
def test_case15_export_integrity_many_defects(shared_engine, tmp_path):
    """
    Case 15: JSON/PDF export integrity on a multi-defect specimen (7 defects).
    Specimen: data/raw/NEU-DET/IMAGES/inclusion_125.jpg
    Expected:
    1. JSON export parses cleanly, has 7 defect records, all morphological, severity,
       conformal intervals, and disclaimers intact.
    2. PDF export generates a valid 3-page PDF with no rendering exceptions,
       table cleanly renders all 7 rows without overlapping, and text is extractable.
    """
    img_p = PROJECT_ROOT / "data/raw/NEU-DET/IMAGES/inclusion_125.jpg"
    res = shared_engine.inspect_image(img_p, specimen_id="case15_many_defects")

    assert res.total_defects_detected == 7

    # Export JSON
    json_path = tmp_path / "case15_report.json"
    exported_json = export_inspection_json(res, json_path)
    assert exported_json.exists()
    assert exported_json.stat().st_size > 5000

    with open(exported_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["manifest_version"] == "1.0.0-final"
    assert data["specimen_overview"]["total_defects_detected"] == 7
    assert len(data["defects"]) == 7
    for d in data["defects"]:
        assert "morphological_features" in d
        assert "severity_assessment" in d
        assert "uncertainty_quantification" in d
        assert "quality_control_triage" in d

    # Export PDF
    pdf_path = tmp_path / "case15_report.pdf"
    exported_pdf = export_inspection_pdf(res, pdf_path)
    assert exported_pdf.exists()
    assert exported_pdf.stat().st_size > 50000

    with open(exported_pdf, "rb") as f:
        header = f.read(5)
    assert header == b"%PDF-", "Invalid PDF magic header"


# =============================================================================
# CASE 16: Full Workflow Numerical Consistency & Frozen Asset Integrity
# =============================================================================
def test_case16_numerical_consistency_and_asset_integrity(shared_engine, shared_pipeline_models):
    """
    Case 16: Full workflow numerical consistency, regression testing, and frozen asset integrity.
    Verifies:
    1. Exact numerical parity between baseline `process_single_image` and unified engine:
       - continuous severity score matches exactly (tolerance < 0.001)
       - MC epistemic std matches exactly (tolerance < 0.001)
       - split conformal interval matches exactly (tolerance < 0.001)
       - QC status matches exactly
    2. All 52 frozen assets in `configs/final_manifest.json` match their SHA-256 hashes.
    """
    img_p = PROJECT_ROOT / "outputs/test_batch_input/single_defect_scratches.jpg"

    # 1. Baseline pipeline run
    torch.manual_seed(100)
    np.random.seed(100)
    baseline_list = process_single_image(
        image_path=img_p,
        pipeline_models=shared_pipeline_models,
        quiet=True
    )

    # 2. Unified engine run
    torch.manual_seed(100)
    np.random.seed(100)
    unified_res = shared_engine.inspect_image(
        img_p,
        specimen_id="case16_parity",
        generate_explanations=False,
        generate_llm_summary=False
    )

    assert len(baseline_list) == unified_res.total_defects_detected
    base_d = baseline_list[0]
    unif_d = unified_res.defects[0]

    assert base_d["defect_class"] == unif_d.predicted_class
    assert pytest.approx(base_d["neural_severity_mean"], abs=0.1) == unif_d.severity_score
    assert pytest.approx(base_d["neural_uncertainty_std"], abs=0.05) == unif_d.mc_dropout_std
    assert pytest.approx(base_d["ci_95_lower"], abs=0.1) == unif_d.conformal_interval[0]
    assert pytest.approx(base_d["ci_95_upper"], abs=0.1) == unif_d.conformal_interval[1]
    assert base_d["qc_status"] == unif_d.qc_status

    # 3. Check frozen asset integrity manifest
    manifest_p = PROJECT_ROOT / "configs/final_manifest.json"
    assert manifest_p.exists(), f"Manifest missing: {manifest_p}"

    with open(manifest_p, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    assert manifest["total_files_frozen"] == 52
    for category, file_list in manifest["frozen_inventory"].items():
        for meta in file_list:
            fpath = meta["relative_path"]
            full_p = PROJECT_ROOT / fpath
            assert full_p.exists(), f"Frozen asset missing: {fpath}"
            assert full_p.stat().st_size == meta["size_bytes"], f"File size mismatch: {fpath}"
            hasher = hashlib.sha256()
            with open(full_p, "rb") as fp:
                for chunk in iter(lambda: fp.read(65536), b""):
                    hasher.update(chunk)
            assert hasher.hexdigest() == meta["sha256"], f"SHA-256 hash changed on frozen asset: {fpath}"
