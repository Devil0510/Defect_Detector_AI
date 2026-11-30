"""Regression: the rule-based fallback must not crash on classes outside the curated knowledge base
(e.g. the 10 GC10-DET classes), since it is documented as an infallible fallback."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.assistant.llm_client import LocalRuleBasedClient
from src.assistant.report_interpreter import DefectReportInterpreter


def _report(cls):
    return {
        "specimen_id": "s1", "original_filename": "s1.jpg", "total_defects_detected": 1,
        "requires_human_inspection": True,
        "defects": [{
            "defect_id": 1, "predicted_class": cls, "detector_confidence": 0.81,
            "bounding_box": [10.0, 20.0, 110.0, 90.0], "neural_severity_mean": 63.5,
            "neural_severity_grade": "High", "neural_severity_std": 1.1,
            "conformal_interval_lower": 58.7, "conformal_interval_upper": 68.3,
            "conformal_interval_width": 9.6, "qc_status": "HUMAN_REVIEW_REQUIRED",
            "human_triage_required": True,
        }],
    }


@pytest.mark.parametrize("cls", ["rolled_pit", "crease", "waist_folding", "totally_unknown_class"])
def test_rule_based_structured_report_handles_unknown_class(cls):
    interp = DefectReportInterpreter(llm_client=LocalRuleBasedClient())
    resp = interp.generate_structured_inspection(_report(cls), defect_index=1)
    assert resp.is_fallback is True
    assert resp.requires_human_review is True
    assert resp.severity_interpretation.strip()
