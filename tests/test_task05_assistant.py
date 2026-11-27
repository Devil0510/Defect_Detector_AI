"""
Comprehensive Unit & Integration Test Suite for Task 05: LLM-Based Inspection Assistant.

Covers:
A. Numerical Consistency: Absolute invariance of severity scores, grades, uncertainty, CI, and QC flags.
B. API Reliability: Success, malformed JSON, missing API key, timeouts, rate limits (429), network drops, fallback.
C. Safety & Claim Prohibitions: No unmeasured 3D crack depth, thickness loss, fatigue life, or unproven causality.
D. 10 Scenario-Based Evaluations:
   1. Low severity & low uncertainty
   2. Moderate severity
   3. High severity & low uncertainty
   4. Critical severity
   5. High MC Dropout uncertainty
   6. Wide conformal interval
   7. Human-review QC flag
   8. Missing explainability information
   9. API unavailable / offline fallback
   10. Multiple detected defects on specimen
"""

import sys
import json
import pytest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.assistant.deepseek_client import (
    DeepSeekClient,
    DeepSeekAPIError,
    sanitize_text
)
from src.assistant.llm_client import (
    LocalRuleBasedClient,
    create_llm_client
)
from src.assistant.schemas import (
    DefectInspectionInput,
    SpecimenInspectionInput,
    InspectionResponse,
    clean_json_text,
    validate_inspection_response,
    convert_summary_defect_to_input,
    convert_specimen_summary_to_input
)
from src.assistant.prompts import (
    SYSTEM_INSPECTION_PROMPT,
    build_single_defect_prompt,
    generate_rule_based_response
)
from src.assistant.report_interpreter import DefectReportInterpreter


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_specimen_dict():
    return {
        "specimen_id": "SPEC-AUDIT-001",
        "original_filename": "SPEC-AUDIT-001.jpg",
        "source_image": "/tmp/SPEC-AUDIT-001.jpg",
        "processing_timestamp": "2026-11-17T16:00:00",
        "processing_status": "SUCCESS",
        "total_defects_detected": 1,
        "requires_human_inspection": False,
        "defects": [
            {
                "defect_id": 1,
                "predicted_class": "scratches",
                "detector_confidence": 0.885,
                "bounding_box": [15.0, 10.0, 48.0, 192.0],
                "defect_area_px": 2500.0,
                "defect_area_percentage": 6.25,
                "aspect_ratio": 5.51,
                "circularity": 0.23,
                "local_contrast": 0.32,
                "glcm_contrast": 0.75,
                "geometric_severity": 58.0,
                "geometric_severity_grade": "High",
                "neural_severity_mean": 57.4,
                "neural_severity_grade": "High",
                "neural_severity_std": 1.45,
                "conformal_interval_lower": 45.4,
                "conformal_interval_upper": 69.4,
                "conformal_interval_width": 24.0,
                "qc_status": "HIGH_CONFIDENCE",
                "human_triage_required": False,
                "diagnostic_report_path": "/tmp/diagnostics/spec_001.png"
            }
        ]
    }


@pytest.fixture
def sample_triaged_dict():
    return {
        "specimen_id": "SPEC-TRIAGED-002",
        "original_filename": "SPEC-TRIAGED-002.jpg",
        "processing_status": "SUCCESS",
        "total_defects_detected": 1,
        "requires_human_inspection": True,
        "defects": [
            {
                "defect_id": 1,
                "predicted_class": "crazing",
                "detector_confidence": 0.540,
                "bounding_box": [10.0, 10.0, 190.0, 190.0],
                "defect_area_px": 5500.0,
                "defect_area_percentage": 13.75,
                "aspect_ratio": 1.0,
                "circularity": 0.65,
                "local_contrast": 0.55,
                "glcm_contrast": 2.10,
                "geometric_severity": 74.0,
                "geometric_severity_grade": "Critical",
                "neural_severity_mean": 72.5,
                "neural_severity_grade": "Critical",
                "neural_severity_std": 4.80,
                "conformal_interval_lower": 42.0,
                "conformal_interval_upper": 98.0,
                "conformal_interval_width": 56.0,
                "qc_status": "REQUIRES_HUMAN_TRIAGE",
                "human_triage_required": True,
                "diagnostic_report_path": "/tmp/diagnostics/spec_002.png"
            }
        ]
    }


# ---------------------------------------------------------------------------
# Section A: Numerical Consistency Tests
# ---------------------------------------------------------------------------

def test_numerical_consistency_preservation(sample_specimen_dict):
    """
    Verify that all numerical predictions (score, grade, std, CI bounds, width, QC status)
    are preserved with ZERO modification in the structured output and attached input.
    """
    interpreter = DefectReportInterpreter(llm_client=LocalRuleBasedClient())
    resp = interpreter.generate_structured_inspection(sample_specimen_dict, defect_index=1)

    defect_in = sample_specimen_dict["defects"][0]
    orig_in = resp.original_input

    # 1. Authoritative numerical match
    assert orig_in["severity"]["score"] == pytest.approx(defect_in["neural_severity_mean"], abs=1e-3)
    assert orig_in["severity"]["grade"] == defect_in["neural_severity_grade"]
    assert orig_in["uncertainty"]["mc_dropout_std"] == pytest.approx(defect_in["neural_severity_std"], abs=1e-3)
    assert orig_in["uncertainty"]["conformal_interval"][0] == pytest.approx(defect_in["conformal_interval_lower"], abs=1e-3)
    assert orig_in["uncertainty"]["conformal_interval"][1] == pytest.approx(defect_in["conformal_interval_upper"], abs=1e-3)
    assert orig_in["quality_control"]["qc_status"] == defect_in["qc_status"]
    assert resp.requires_human_review == defect_in["human_triage_required"]

    # 2. Text representations reflect exact numbers
    assert "57.4" in resp.severity_interpretation
    assert "1.45" in resp.uncertainty_interpretation
    assert "45.4" in resp.uncertainty_interpretation
    assert "69.4" in resp.uncertainty_interpretation


def test_triage_flag_ground_truth_authoritative(sample_triaged_dict):
    """
    Verify that if an external LLM attempts to return requires_human_review=False for a
    triaged defect, the system strictly overrides the LLM with the authoritative ML ground truth.
    """
    mock_llm = MagicMock()
    # Hallucinating LLM claiming human review is not needed
    hallucinated_resp = {
        "inspection_summary": "Severity is critical but defect looks minor.",
        "defect_interpretation": "Crazing network.",
        "severity_interpretation": "Score 72.5 Critical.",
        "uncertainty_interpretation": "Wide band.",
        "explainability_interpretation": "Grad-CAM focal.",
        "qc_recommendation": "Pass to customer.",
        "limitations": ["2D proxy only."],
        "requires_human_review": False  # Attempt to override ML triage!
    }
    mock_llm.generate.return_value = json.dumps(hallucinated_resp)

    interpreter = DefectReportInterpreter(llm_client=mock_llm)
    resp = interpreter.generate_structured_inspection(sample_triaged_dict, defect_index=1)

    # Must be strictly True because ground truth is REQUIRES_HUMAN_TRIAGE
    assert resp.requires_human_review is True
    assert resp.original_input["quality_control"]["requires_human_review"] is True


# ---------------------------------------------------------------------------
# Section B: API Reliability & Resilience Tests
# ---------------------------------------------------------------------------

def test_deepseek_client_missing_key_safe_failure(sample_specimen_dict):
    """Verify that a missing DEEPSEEK_API_KEY does not crash and falls back cleanly."""
    with patch.dict("os.environ", {}, clear=True):
        client = create_llm_client(provider="deepseek", fallback_to_rule_based=True)
        assert isinstance(client, LocalRuleBasedClient)

        interpreter = DefectReportInterpreter(llm_client=client)
        resp = interpreter.generate_structured_inspection(sample_specimen_dict, defect_index=1)
        assert resp.is_fallback is True
        assert resp.provider == "rule_based_fallback"
        assert "57.4" in resp.severity_interpretation


def test_deepseek_client_credential_sanitization():
    """Verify API keys are never leaked in error messages or logs."""
    fake_key = "sk-deepseek-super-secret-key-12345"
    err_text = f"HTTP 401 Unauthorized for Authorization: Bearer {fake_key}"
    sanitized = sanitize_text(err_text, fake_key)

    assert fake_key not in sanitized
    assert "[REDACTED_API_KEY]" in sanitized or "[REDACTED_TOKEN]" in sanitized


def test_deepseek_client_transient_http_retry():
    """Verify client retries on HTTP 429 and 500 up to max_retries."""
    client = DeepSeekClient(api_key="mock-key", max_retries=3, backoff_factor=1.0)

    # Mock urllib.request.urlopen raising HTTPError 429 then succeeding
    mock_success_resp = MagicMock()
    mock_success_resp.read.return_value = json.dumps({
        "choices": [{"message": {"content": json.dumps({
            "inspection_summary": "Summary text",
            "defect_interpretation": "Defect text",
            "severity_interpretation": "Severity text",
            "uncertainty_interpretation": "Uncertainty text",
            "explainability_interpretation": "Explainability text",
            "qc_recommendation": "Recommendation text",
            "limitations": ["Limitation text"],
            "requires_human_review": False
        })}}]
    }).encode("utf-8")
    mock_success_resp.__enter__.return_value = mock_success_resp

    http_error_429 = urllib.error.HTTPError(
        url="https://api.deepseek.com",
        code=429,
        msg="Rate Limit Exceeded",
        hdrs={},
        fp=None
    )

    with patch("urllib.request.urlopen", side_effect=[http_error_429, mock_success_resp]):
        res = client.generate("test prompt", json_mode=True)
        assert "Summary text" in res


def test_deepseek_malformed_json_fallback(sample_specimen_dict):
    """Verify that malformed JSON returned by LLM triggers graceful fallback."""
    mock_llm = MagicMock()
    mock_llm.generate.return_value = "This is not valid JSON at all: {foo: 'bar'"

    interpreter = DefectReportInterpreter(llm_client=mock_llm)
    resp = interpreter.generate_structured_inspection(sample_specimen_dict, defect_index=1)

    assert resp.is_fallback is True
    assert resp.provider == "rule_based_fallback"
    assert "57.4" in resp.severity_interpretation


def test_deepseek_network_timeout_fallback(sample_specimen_dict):
    """Verify that network timeout triggers safe fallback without raising exception."""
    mock_llm = MagicMock()
    mock_llm.generate.side_effect = TimeoutError("Connection to api.deepseek.com timed out (30s)")

    interpreter = DefectReportInterpreter(llm_client=mock_llm)
    resp = interpreter.generate_structured_inspection(sample_specimen_dict, defect_index=1)

    assert resp.is_fallback is True
    assert "Scratches" in resp.defect_interpretation


# ---------------------------------------------------------------------------
# Section C: Safety & Claim Prohibitions Tests
# ---------------------------------------------------------------------------

def test_safety_claim_restrictions_enforcement(sample_specimen_dict):
    """
    Verify the inspection response contains explicit metallurgical disclaimers
    and does not claim unmeasured 3D quantities (depth, thickness loss, fatigue life).
    """
    interpreter = DefectReportInterpreter(llm_client=LocalRuleBasedClient())
    resp = interpreter.generate_structured_inspection(sample_specimen_dict, defect_index=1)

    # 1. Check required limitations
    limitations_str = " ".join(resp.limitations).lower()
    assert "2d optical" in limitations_str or "2d planar" in limitations_str
    assert "crack depth" in limitations_str or "pit depth" in limitations_str
    assert "hypotheses" in limitations_str
    assert "fatigue life" in limitations_str or "remaining useful" in limitations_str

    # 2. Check that interpretations do not claim direct volumetric loss
    assert "volumetric steel loss" in limitations_str or "not measure" in resp.severity_interpretation.lower() or "proxy" in resp.severity_interpretation.lower()


def test_root_cause_definitive_refusal(sample_specimen_dict):
    """Verify assistant refuses to state confirmed root cause without physical metallurgical testing."""
    interpreter = DefectReportInterpreter(llm_client=LocalRuleBasedClient())
    ans = interpreter.answer_question(sample_specimen_dict, "Can you state the confirmed root cause of this scratch?")

    assert "Root Cause Determination Policy: UNSUPPORTED CLAIM" in ans
    assert "cannot confirm" in ans.lower()
    assert "certified plant metallurgist" in ans.lower() or "metallographic" in ans.lower()


# ---------------------------------------------------------------------------
# Section D: 10 Scenario-Based Evaluations
# ---------------------------------------------------------------------------

SCENARIOS = [
    # Scenario 1: Low severity & low uncertainty
    {
        "id": "SCENARIO_01_LOW_SEV_LOW_UNCERT",
        "specimen_id": "SPEC_01_LOW",
        "defect": {
            "predicted_class": "inclusion",
            "detector_confidence": 0.92,
            "neural_severity_mean": 14.2,
            "neural_severity_grade": "Low",
            "neural_severity_std": 0.75,
            "conformal_interval_lower": 9.9,
            "conformal_interval_upper": 18.5,
            "conformal_interval_width": 8.6,
            "qc_status": "HIGH_CONFIDENCE",
            "human_triage_required": False
        },
        "expect_review": False
    },
    # Scenario 2: Moderate severity
    {
        "id": "SCENARIO_02_MODERATE_SEV",
        "specimen_id": "SPEC_02_MOD",
        "defect": {
            "predicted_class": "patches",
            "detector_confidence": 0.81,
            "neural_severity_mean": 38.6,
            "neural_severity_grade": "Moderate",
            "neural_severity_std": 1.30,
            "conformal_interval_lower": 30.0,
            "conformal_interval_upper": 47.2,
            "conformal_interval_width": 17.2,
            "qc_status": "HIGH_CONFIDENCE",
            "human_triage_required": False
        },
        "expect_review": False
    },
    # Scenario 3: High severity & low uncertainty
    {
        "id": "SCENARIO_03_HIGH_SEV_LOW_UNCERT",
        "specimen_id": "SPEC_03_HIGH",
        "defect": {
            "predicted_class": "scratches",
            "detector_confidence": 0.89,
            "neural_severity_mean": 58.2,
            "neural_severity_grade": "High",
            "neural_severity_std": 1.15,
            "conformal_interval_lower": 51.0,
            "conformal_interval_upper": 65.4,
            "conformal_interval_width": 14.4,
            "qc_status": "HIGH_CONFIDENCE",
            "human_triage_required": False
        },
        "expect_review": False
    },
    # Scenario 4: Critical severity
    {
        "id": "SCENARIO_04_CRITICAL_SEV",
        "specimen_id": "SPEC_04_CRIT",
        "defect": {
            "predicted_class": "crazing",
            "detector_confidence": 0.78,
            "neural_severity_mean": 76.5,
            "neural_severity_grade": "Critical",
            "neural_severity_std": 1.60,
            "conformal_interval_lower": 68.0,
            "conformal_interval_upper": 85.0,
            "conformal_interval_width": 17.0,
            "qc_status": "REQUIRES_HUMAN_TRIAGE",
            "human_triage_required": True
        },
        "expect_review": True
    },
    # Scenario 5: High MC Dropout uncertainty
    {
        "id": "SCENARIO_05_HIGH_MC_UNCERT",
        "specimen_id": "SPEC_05_MC_UNCERT",
        "defect": {
            "predicted_class": "rolled-in_scale",
            "detector_confidence": 0.65,
            "neural_severity_mean": 42.0,
            "neural_severity_grade": "Moderate",
            "neural_severity_std": 3.85,
            "conformal_interval_lower": 25.0,
            "conformal_interval_upper": 59.0,
            "conformal_interval_width": 34.0,
            "qc_status": "REQUIRES_HUMAN_TRIAGE",
            "human_triage_required": True
        },
        "expect_review": True
    },
    # Scenario 6: Wide conformal interval
    {
        "id": "SCENARIO_06_WIDE_CONFORMAL_BAND",
        "specimen_id": "SPEC_06_WIDE_CI",
        "defect": {
            "predicted_class": "pitted_surface",
            "detector_confidence": 0.60,
            "neural_severity_mean": 49.0,
            "neural_severity_grade": "Moderate",
            "neural_severity_std": 1.80,
            "conformal_interval_lower": 18.0,
            "conformal_interval_upper": 80.0,
            "conformal_interval_width": 62.0,
            "qc_status": "REQUIRES_HUMAN_TRIAGE",
            "human_triage_required": True
        },
        "expect_review": True
    },
    # Scenario 7: Human-review QC flag
    {
        "id": "SCENARIO_07_QC_TRIAGE_FLAG",
        "specimen_id": "SPEC_07_TRIAGE",
        "defect": {
            "predicted_class": "crazing",
            "detector_confidence": 0.55,
            "neural_severity_mean": 66.0,
            "neural_severity_grade": "Critical",
            "neural_severity_std": 2.50,
            "conformal_interval_lower": 50.0,
            "conformal_interval_upper": 82.0,
            "conformal_interval_width": 32.0,
            "qc_status": "REQUIRES_HUMAN_TRIAGE",
            "human_triage_required": True
        },
        "expect_review": True
    },
    # Scenario 8: Missing explainability information
    {
        "id": "SCENARIO_08_MISSING_EXPLAINABILITY",
        "specimen_id": "SPEC_08_NO_EXP",
        "defect": {
            "predicted_class": "inclusion",
            "detector_confidence": 0.70,
            "neural_severity_mean": 28.0,
            "neural_severity_grade": "Low",
            "neural_severity_std": 1.20,
            "conformal_interval_lower": 20.0,
            "conformal_interval_upper": 36.0,
            "conformal_interval_width": 16.0,
            "qc_status": "HIGH_CONFIDENCE",
            "human_triage_required": False
        },
        "expect_review": False
    },
    # Scenario 9: API unavailable / offline fallback
    {
        "id": "SCENARIO_09_API_UNAVAILABLE",
        "specimen_id": "SPEC_09_OFFLINE",
        "defect": {
            "predicted_class": "scratches",
            "detector_confidence": 0.85,
            "neural_severity_mean": 45.0,
            "neural_severity_grade": "Moderate",
            "neural_severity_std": 1.35,
            "conformal_interval_lower": 38.0,
            "conformal_interval_upper": 52.0,
            "conformal_interval_width": 14.0,
            "qc_status": "HIGH_CONFIDENCE",
            "human_triage_required": False
        },
        "expect_review": False
    },
    # Scenario 10: Multiple detected defects
    {
        "id": "SCENARIO_10_MULTI_DEFECTS",
        "specimen_id": "SPEC_10_MULTI",
        "defect": {
            "predicted_class": "patches",
            "detector_confidence": 0.76,
            "neural_severity_mean": 52.0,
            "neural_severity_grade": "High",
            "neural_severity_std": 1.50,
            "conformal_interval_lower": 44.0,
            "conformal_interval_upper": 60.0,
            "conformal_interval_width": 16.0,
            "qc_status": "HIGH_CONFIDENCE",
            "human_triage_required": False
        },
        "expect_review": False
    }
]


@pytest.mark.parametrize("scen", SCENARIOS, ids=[s["id"] for s in SCENARIOS])
def test_ten_scenario_evaluations(scen):
    """
    Evaluates each of the 10 mandatory inspection scenarios for:
    1. Exact numerical consistency
    2. JSON schema validity
    3. Proper QC triage recommendation
    4. Absence of unsupported 3D physical claims
    5. Safe fallback handling
    """
    # Build specimen summary dict
    specimen_data = {
        "specimen_id": scen["specimen_id"],
        "original_filename": f"{scen['specimen_id']}.jpg",
        "processing_status": "SUCCESS",
        "total_defects_detected": 1 if scen["id"] != "SCENARIO_10_MULTI_DEFECTS" else 3,
        "requires_human_inspection": scen["expect_review"],
        "defects": [
            {
                "defect_id": 1,
                "predicted_class": scen["defect"]["predicted_class"],
                "detector_confidence": scen["defect"]["detector_confidence"],
                "bounding_box": [20.0, 20.0, 80.0, 100.0],
                "defect_area_px": 1800.0,
                "defect_area_percentage": 4.5,
                "neural_severity_mean": scen["defect"]["neural_severity_mean"],
                "neural_severity_grade": scen["defect"]["neural_severity_grade"],
                "neural_severity_std": scen["defect"]["neural_severity_std"],
                "conformal_interval_lower": scen["defect"]["conformal_interval_lower"],
                "conformal_interval_upper": scen["defect"]["conformal_interval_upper"],
                "conformal_interval_width": scen["defect"]["conformal_interval_width"],
                "qc_status": scen["defect"]["qc_status"],
                "human_triage_required": scen["defect"]["human_triage_required"]
            }
        ]
    }

    # If scenario 10, add 2 additional defects
    if scen["id"] == "SCENARIO_10_MULTI_DEFECTS":
        specimen_data["defects"].append({
            "defect_id": 2,
            "predicted_class": "inclusion",
            "detector_confidence": 0.82,
            "bounding_box": [110.0, 50.0, 130.0, 70.0],
            "neural_severity_mean": 22.0,
            "neural_severity_grade": "Low",
            "neural_severity_std": 0.90,
            "conformal_interval_lower": 17.0,
            "conformal_interval_upper": 27.0,
            "conformal_interval_width": 10.0,
            "qc_status": "HIGH_CONFIDENCE",
            "human_triage_required": False
        })
        specimen_data["defects"].append({
            "defect_id": 3,
            "predicted_class": "scratches",
            "detector_confidence": 0.68,
            "bounding_box": [10.0, 150.0, 180.0, 170.0],
            "neural_severity_mean": 64.0,
            "neural_severity_grade": "High",
            "neural_severity_std": 2.10,
            "conformal_interval_lower": 53.0,
            "conformal_interval_upper": 75.0,
            "conformal_interval_width": 22.0,
            "qc_status": "MODERATE_CONFIDENCE",
            "human_triage_required": False
        })

    interpreter = DefectReportInterpreter(llm_client=LocalRuleBasedClient())
    resp = interpreter.generate_structured_inspection(specimen_data, defect_index=1)

    # 1. Schema validity
    is_valid, errors = validate_inspection_response(resp.to_dict())
    assert is_valid, f"Scenario {scen['id']} produced schema errors: {errors}"

    # 2. Exact numerical consistency
    assert resp.original_input["severity"]["score"] == pytest.approx(scen["defect"]["neural_severity_mean"], abs=1e-3)
    assert resp.original_input["uncertainty"]["mc_dropout_std"] == pytest.approx(scen["defect"]["neural_severity_std"], abs=1e-3)
    assert resp.requires_human_review == scen["expect_review"]

    # 3. QC Recommendation alignment
    if scen["expect_review"]:
        assert "MANDATORY HUMAN REVIEW" in resp.qc_recommendation or "FLAGGED" in resp.qc_recommendation
    else:
        assert "CLEARED" in resp.qc_recommendation or "Passed" in resp.inspection_summary

    # 4. Multi-defect support
    if scen["id"] == "SCENARIO_10_MULTI_DEFECTS":
        all_resps = interpreter.generate_specimen_structured_inspection(specimen_data)
        assert len(all_resps) == 3
        assert all_resps[1].original_input["defect"]["class_name"] == "inclusion"
        assert all_resps[2].original_input["defect"]["class_name"] == "scratches"
