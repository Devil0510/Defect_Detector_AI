"""
Unit and Integration Tests for Defect Assistant & Report Interpreter.

Verifies:
1. Valid report interpretation and domain knowledge injection.
2. Missing field handling and schema resilience.
3. Graceful fallback on LLM failure.
4. Unsupported root-cause claim refusal.
5. High-uncertainty triage enforcement.
6. Absolute preservation of original report data (no mutation of values or flags).
7. Mock external LLM provider integration.
"""

import sys
import copy
from pathlib import Path
import pytest
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.assistant.knowledge_base import (
    DEFECT_KNOWLEDGE_BASE,
    get_defect_knowledge,
    get_supported_defect_classes
)
from src.assistant.llm_client import (
    BaseLLMClient,
    LocalRuleBasedClient,
    OllamaClient,
    create_llm_client
)
from src.assistant.report_interpreter import (
    DefectReportInterpreter,
    PROXY_DISCLAIMER,
    FACT_PREDICTION_DISTINCTION
)

@pytest.fixture
def sample_valid_report():
    return {
        "specimen_id": "test_specimen_001",
        "original_filename": "test_specimen_001.jpg",
        "source_image": "/tmp/test_specimen_001.jpg",
        "processing_timestamp": "2026-10-28T10:00:00.000000",
        "processing_status": "SUCCESS",
        "total_defects_detected": 1,
        "requires_human_inspection": False,
        "defects": [
            {
                "defect_id": 1,
                "predicted_class": "scratches",
                "detector_confidence": 0.825,
                "bounding_box": [10.0, 15.0, 45.0, 180.0],
                "defect_area_px": 1250.0,
                "defect_area_percentage": 3.125,
                "aspect_ratio": 4.71,
                "circularity": 0.285,
                "local_contrast": 0.320,
                "glcm_contrast": 0.85,
                "geometric_severity": 54.2,
                "geometric_severity_grade": "High",
                "neural_severity_mean": 53.8,
                "neural_severity_std": 2.10,
                "conformal_interval_lower": 41.8,
                "conformal_interval_upper": 65.8,
                "conformal_interval_width": 24.0,
                "qc_status": "HIGH_CONFIDENCE",
                "human_triage_required": False,
                "diagnostic_report_path": "/tmp/diagnostics/defect_001.png"
            }
        ]
    }

@pytest.fixture
def sample_triaged_report():
    return {
        "specimen_id": "test_triaged_specimen",
        "original_filename": "test_triaged.jpg",
        "processing_status": "SUCCESS",
        "total_defects_detected": 1,
        "requires_human_inspection": True,
        "defects": [
            {
                "defect_id": 1,
                "predicted_class": "crazing",
                "detector_confidence": 0.520,
                "bounding_box": [5.0, 5.0, 195.0, 195.0],
                "defect_area_px": 5400.0,
                "defect_area_percentage": 13.5,
                "geometric_severity": 72.5,
                "geometric_severity_grade": "Critical",
                "neural_severity_mean": 68.0,
                "neural_severity_std": 5.40,
                "conformal_interval_lower": 35.0,
                "conformal_interval_upper": 100.0,
                "conformal_interval_width": 65.0,
                "qc_status": "REQUIRES_HUMAN_TRIAGE",
                "human_triage_required": True
            }
        ]
    }


def test_knowledge_base_completeness():
    """Verify all 6 canonical NEU classes are documented with complete fields."""
    canonical_classes = ["scratches", "patches", "pitted_surface", "crazing", "inclusion", "rolled-in_scale"]
    supported = get_supported_defect_classes()
    for cls_name in canonical_classes:
        assert cls_name in supported
        kb = get_defect_knowledge(cls_name)
        assert kb is not None
        assert "display_name" in kb
        assert "morphology" in kb
        assert len(kb["possible_causes"]) >= 3
        assert len(kb["preventive_measures"]) >= 3
        assert len(kb["follow_up_inspections"]) >= 2
        assert len(kb["standard_references"]) >= 1


def test_valid_report_interpretation(sample_valid_report):
    """Verify standard interpretation contains tables, domain context, and disclaimers."""
    interpreter = DefectReportInterpreter()
    text = interpreter.interpret_report(sample_valid_report)

    assert "test_specimen_001" in text
    assert "2D Image-Derived Severity Proxy Disclaimer" in text
    assert "Evidence & Ground-Truth Distinction" in text
    assert "Quantitative Detection & Severity Summary" in text
    assert "scratches" in text
    assert "82.5%" in text
    assert "54.2" in text
    assert "[41.8, 65.8]" in text
    assert "Potential Manufacturing Causes (Hypotheses):" in text
    assert "EN 10163" in text


def test_missing_fields_graceful_handling():
    """Verify interpreter survives sparse or corrupted reports without throwing."""
    sparse_report = {
        "specimen_id": "sparse_001",
        "defects": [
            {
                "defect_id": 1,
                "predicted_class": "inclusion"
                # Missing all numerical severity, bounding box, confidence, and CI fields
            }
        ]
    }
    interpreter = DefectReportInterpreter()
    text = interpreter.interpret_report(sparse_report)

    assert "sparse_001" in text
    assert "inclusion" in text
    assert "N/A" in text  # Graceful fallback for missing confidence and severity
    assert "2D Image-Derived Severity Proxy Disclaimer" in text


def test_empty_defects_report():
    """Verify nominal specimen with no defects produces clean summary."""
    clean_report = {
        "specimen_id": "nominal_specimen",
        "defects": []
    }
    interpreter = DefectReportInterpreter()
    text = interpreter.interpret_report(clean_report)

    assert "nominal_specimen" in text
    assert "No surface defects or anomalies were identified" in text


def test_llm_failure_graceful_fallback(sample_valid_report):
    """Verify that an external LLM raising an exception does not crash interpretation."""
    failing_client = MagicMock(spec=BaseLLMClient)
    failing_client.generate.side_effect = ConnectionError("Could not reach remote LLM server")

    interpreter = DefectReportInterpreter(llm_client=failing_client)
    # Must NOT raise exception; must return valid rule-based text
    text = interpreter.interpret_report(sample_valid_report)

    assert "test_specimen_001" in text
    assert "Quantitative Detection & Severity Summary" in text
    assert "scratches" in text


def test_unsupported_root_cause_refusal(sample_valid_report):
    """Verify assistant refuses to assert confirmed root cause from 2D images."""
    interpreter = DefectReportInterpreter()
    ans = interpreter.answer_question(
        sample_valid_report,
        question="Can you confirm the definitive root cause of this defect with 100% certainty?"
    )

    assert "Root Cause Determination Policy: UNSUPPORTED CLAIM" in ans
    assert "cannot confirm" in ans.lower()
    assert "2D surface planar optical imagery" in ans
    assert "Possible Manufacturing Hypotheses:" in ans
    assert "certified plant metallurgist" in ans.lower()


def test_high_uncertainty_triage_enforcement(sample_triaged_report):
    """Verify triage alert is prominently rendered and shipment is prohibited."""
    interpreter = DefectReportInterpreter()
    report_text = interpreter.interpret_report(sample_triaged_report)

    assert "MANDATORY HUMAN REVIEW REQUIRED" in report_text
    assert "FLAGGED FOR TRIAGE" in report_text

    # Ask delivery eligibility
    delivery_ans = interpreter.answer_question(sample_triaged_report, "Is this coil acceptable to ship to customer?")
    assert "MANDATORY HUMAN REVIEW REQUIRED" in delivery_ans
    assert "Do not ship or approve" in delivery_ans


def test_preservation_of_original_results(sample_valid_report):
    """Verify the interpreter treats input data as read-only and never mutates original dict."""
    original_copy = copy.deepcopy(sample_valid_report)
    interpreter = DefectReportInterpreter()

    _ = interpreter.interpret_report(sample_valid_report)
    _ = interpreter.answer_question(sample_valid_report, "What caused this?")
    _ = interpreter.answer_question(sample_valid_report, "What is the conformal interval?")
    _ = interpreter.answer_question(sample_valid_report, "Can you confirm root cause?")

    # Assert exact deep equality to ensure zero mutation
    assert sample_valid_report == original_copy


def test_mock_external_llm_provider(sample_valid_report):
    """Verify integration when custom instruction model is provided and succeeds."""
    mock_client = MagicMock(spec=BaseLLMClient)
    mock_client.generate.return_value = "Mocked LLM Response: Defect is within acceptable operational threshold."

    interpreter = DefectReportInterpreter(llm_client=mock_client)
    ans = interpreter.answer_question(sample_valid_report, "How does this compare to batch standards?")

    assert "Mocked LLM Response" in ans
    assert mock_client.generate.call_count >= 1
