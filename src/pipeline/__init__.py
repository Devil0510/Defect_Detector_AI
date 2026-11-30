"""
Unified Pipeline Module for Steel Defect Inspection System.
Integrates detection, feature extraction, multimodal severity estimation,
epistemic uncertainty quantification, split conformal calibration,
QC triage, explainability, and LLM diagnostic reporting.
"""

from src.pipeline.integrated_inference import (
    DefectInspectionRecord,
    IntegratedInspectionResult,
    IntegratedSteelInspectionEngine
)

__all__ = [
    "DefectInspectionRecord",
    "IntegratedInspectionResult",
    "IntegratedSteelInspectionEngine"
]
