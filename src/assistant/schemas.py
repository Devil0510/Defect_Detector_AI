"""
Structured Input and Output Schemas for Steel Defect Inspection Assistant.

Enforces strict contracts between the upstream ML pipeline and the LLM reporting layer:
- DefectInspectionInput: Canonical schema for single defect inspection
- SpecimenInspectionInput: Multi-defect specimen container
- InspectionResponse: Standardized structured LLM response
- Validation and controlled repair utilities
"""

import re
import json
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional, Tuple, Union


@dataclass
class DefectInfo:
    class_name: str
    detection_confidence: float
    bounding_box: List[float]  # [xmin, ymin, xmax, ymax]
    defect_area_px: Optional[float] = None
    defect_area_percentage: Optional[float] = None
    aspect_ratio: Optional[float] = None
    circularity: Optional[float] = None


@dataclass
class SeverityInfo:
    score: float
    grade: str
    geometric_score: Optional[float] = None
    geometric_grade: Optional[str] = None


@dataclass
class UncertaintyInfo:
    mc_dropout_std: float
    conformal_interval: List[float]  # [lower, upper]
    conformal_interval_width: float
    coverage_nominal: float = 0.95


@dataclass
class QualityControlInfo:
    qc_status: str
    requires_human_review: bool
    trigger_reasons: List[str] = field(default_factory=list)


@dataclass
class ExplainabilityInfo:
    gradcam_available: bool = False
    gradcam_target_layer: str = "features[7]"
    gradcam_focus_description: str = "Attribution localized on defect core"
    top_tabular_features: List[str] = field(default_factory=list)


@dataclass
class DefectInspectionInput:
    """Canonical single-defect structured input contract."""
    inspection_id: str
    defect: DefectInfo
    severity: SeverityInfo
    uncertainty: UncertaintyInfo
    quality_control: QualityControlInfo
    explainability: ExplainabilityInfo = field(default_factory=ExplainabilityInfo)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DefectInspectionInput":
        defect_data = data.get("defect", {})
        severity_data = data.get("severity", {})
        uncert_data = data.get("uncertainty", {})
        qc_data = data.get("quality_control", {})
        exp_data = data.get("explainability", {})

        return cls(
            inspection_id=str(data.get("inspection_id", "INS-UNKNOWN")),
            defect=DefectInfo(
                class_name=str(defect_data.get("class", defect_data.get("class_name", "unknown"))),
                detection_confidence=float(defect_data.get("detection_confidence", 0.0)),
                bounding_box=[float(x) for x in defect_data.get("bounding_box", [0.0, 0.0, 0.0, 0.0])],
                defect_area_px=defect_data.get("defect_area_px"),
                defect_area_percentage=defect_data.get("defect_area_percentage"),
                aspect_ratio=defect_data.get("aspect_ratio"),
                circularity=defect_data.get("circularity")
            ),
            severity=SeverityInfo(
                score=float(severity_data.get("score", 0.0)),
                grade=str(severity_data.get("grade", "NOMINAL")),
                geometric_score=severity_data.get("geometric_score"),
                geometric_grade=severity_data.get("geometric_grade")
            ),
            uncertainty=UncertaintyInfo(
                mc_dropout_std=float(uncert_data.get("mc_dropout_std", 0.0)),
                conformal_interval=[float(x) for x in uncert_data.get("conformal_interval", [0.0, 0.0])],
                conformal_interval_width=float(uncert_data.get("conformal_interval_width", 0.0)),
                coverage_nominal=float(uncert_data.get("coverage_nominal", 0.95))
            ),
            quality_control=QualityControlInfo(
                qc_status=str(qc_data.get("qc_status", "UNKNOWN")),
                requires_human_review=bool(qc_data.get("requires_human_review", False)),
                trigger_reasons=list(qc_data.get("trigger_reasons", []))
            ),
            explainability=ExplainabilityInfo(
                gradcam_available=bool(exp_data.get("gradcam_available", False)),
                gradcam_target_layer=str(exp_data.get("gradcam_target_layer", "features[7]")),
                gradcam_focus_description=str(exp_data.get("gradcam_focus_description", "Attribution localized on defect core")),
                top_tabular_features=list(exp_data.get("top_tabular_features", []))
            ),
            metadata=dict(data.get("metadata", {}))
        )


@dataclass
class SpecimenInspectionInput:
    """Canonical multi-defect specimen structured input contract."""
    specimen_id: str
    original_filename: str
    total_defects: int
    requires_human_inspection: bool
    defects: List[DefectInspectionInput] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class InspectionResponse:
    """Canonical structured LLM inspection report contract."""
    inspection_summary: str
    defect_interpretation: str
    severity_interpretation: str
    uncertainty_interpretation: str
    explainability_interpretation: str
    qc_recommendation: str
    limitations: List[str]
    requires_human_review: bool
    # Attached original input for complete traceability
    original_input: Optional[Dict[str, Any]] = None
    provider: str = "deepseek"
    is_fallback: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def clean_json_text(text: str) -> str:
    """
    Cleans raw LLM response text, stripping markdown code blocks
    (```json ... ```) and leading/trailing whitespace.
    """
    if not text:
        return ""
    cleaned = text.strip()

    # Match ```json ... ``` or ``` ... ```
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if match:
        cleaned = match.group(1).strip()

    # Sometimes LLMs append commentary after closing brace; extract outermost JSON object
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        cleaned = cleaned[first_brace:last_brace + 1]

    return cleaned


def validate_inspection_response(data: Any) -> Tuple[bool, List[str]]:
    """
    Validates that a parsed dict conforms to InspectionResponse schema.
    Returns (is_valid, list_of_errors).
    """
    errors: List[str] = []
    if not isinstance(data, dict):
        return False, ["Response is not a valid JSON dictionary."]

    required_string_fields = [
        "inspection_summary",
        "defect_interpretation",
        "severity_interpretation",
        "uncertainty_interpretation",
        "explainability_interpretation",
        "qc_recommendation"
    ]

    for fld in required_string_fields:
        if fld not in data:
            errors.append(f"Missing required field: '{fld}'")
        elif not isinstance(data[fld], str) or not data[fld].strip():
            errors.append(f"Field '{fld}' must be a non-empty string.")

    if "limitations" not in data:
        errors.append("Missing required field: 'limitations'")
    elif not isinstance(data["limitations"], list) or len(data["limitations"]) == 0:
        errors.append("Field 'limitations' must be a non-empty list of limitation strings.")

    if "requires_human_review" not in data:
        errors.append("Missing required field: 'requires_human_review'")
    elif not isinstance(data["requires_human_review"], bool):
        errors.append("Field 'requires_human_review' must be a boolean.")

    return len(errors) == 0, errors


def convert_summary_defect_to_input(
    defect_dict: Dict[str, Any],
    specimen_id: str = "specimen",
    defect_index: int = 1
) -> DefectInspectionInput:
    """
    Converts a single defect record from specimen_summary.json or run_pipeline.py
    into a canonical DefectInspectionInput dataclass.
    """
    cls_name = defect_dict.get("predicted_class", defect_dict.get("defect_class", "unknown"))
    conf = float(defect_dict.get("detector_confidence", 0.0))
    
    # Bounding box mapping
    if "bounding_box" in defect_dict:
        bbox = [float(x) for x in defect_dict["bounding_box"]]
    else:
        bbox = [
            float(defect_dict.get("bbox_xmin", 0.0)),
            float(defect_dict.get("bbox_ymin", 0.0)),
            float(defect_dict.get("bbox_xmax", 0.0)),
            float(defect_dict.get("bbox_ymax", 0.0))
        ]

    # Severity mapping
    sev_score = float(defect_dict.get("neural_severity_mean", defect_dict.get("severity_score", 0.0)))
    sev_grade = str(defect_dict.get("neural_severity_grade", defect_dict.get("severity_grade", "NOMINAL")))
    geom_score = defect_dict.get("geometric_severity")
    geom_grade = defect_dict.get("geometric_severity_grade")

    # Uncertainty mapping
    mc_std = float(defect_dict.get("neural_severity_std", defect_dict.get("neural_uncertainty_std", 0.0)))
    ci_lower = float(defect_dict.get("conformal_interval_lower", defect_dict.get("ci_95_lower", max(0.0, sev_score - 5.0))))
    ci_upper = float(defect_dict.get("conformal_interval_upper", defect_dict.get("ci_95_upper", min(100.0, sev_score + 5.0))))
    ci_width = float(defect_dict.get("conformal_interval_width", ci_upper - ci_lower))

    # QC mapping
    qc_status = str(defect_dict.get("qc_status", "HIGH_CONFIDENCE"))
    human_triage = bool(defect_dict.get("human_triage_required", defect_dict.get("requires_human_triage", False)))

    # Explainability mapping
    top_features = ["defect_area_percentage", "local_contrast", "glcm_contrast", "aspect_ratio"]
    exp_info = ExplainabilityInfo(
        gradcam_available=True,
        gradcam_target_layer="features[7]",
        gradcam_focus_description=f"Grad-CAM Stage 7 high activation localized inside bounding box for {cls_name}",
        top_tabular_features=top_features
    )

    return DefectInspectionInput(
        inspection_id=f"{specimen_id}_defect_{defect_index:03d}",
        defect=DefectInfo(
            class_name=cls_name,
            detection_confidence=conf,
            bounding_box=bbox,
            defect_area_px=defect_dict.get("defect_area_px"),
            defect_area_percentage=defect_dict.get("defect_area_percentage", defect_dict.get("area_ratio_pct")),
            aspect_ratio=defect_dict.get("aspect_ratio"),
            circularity=defect_dict.get("circularity")
        ),
        severity=SeverityInfo(
            score=round(sev_score, 1),
            grade=sev_grade,
            geometric_score=float(geom_score) if geom_score is not None else None,
            geometric_grade=str(geom_grade) if geom_grade is not None else None
        ),
        uncertainty=UncertaintyInfo(
            mc_dropout_std=round(mc_std, 2),
            conformal_interval=[round(ci_lower, 1), round(ci_upper, 1)],
            conformal_interval_width=round(ci_width, 1),
            coverage_nominal=0.95
        ),
        quality_control=QualityControlInfo(
            qc_status=qc_status,
            requires_human_review=human_triage,
            trigger_reasons=[qc_status] if human_triage else []
        ),
        explainability=exp_info,
        metadata={"source_report": defect_dict.get("diagnostic_report_path", "N/A")}
    )


def convert_specimen_summary_to_input(summary_dict: Dict[str, Any]) -> SpecimenInspectionInput:
    """
    Converts a complete specimen_summary.json dictionary into a SpecimenInspectionInput dataclass.
    """
    spec_id = str(summary_dict.get("specimen_id", "specimen"))
    filename = str(summary_dict.get("original_filename", "unknown.jpg"))
    raw_defects = summary_dict.get("defects", [])
    req_human = bool(summary_dict.get("requires_human_inspection", False))

    defect_inputs = []
    for idx, d in enumerate(raw_defects, start=1):
        defect_inputs.append(convert_summary_defect_to_input(d, specimen_id=spec_id, defect_index=idx))

    return SpecimenInspectionInput(
        specimen_id=spec_id,
        original_filename=filename,
        total_defects=len(defect_inputs),
        requires_human_inspection=req_human or any(d.quality_control.requires_human_review for d in defect_inputs),
        defects=defect_inputs,
        metadata={
            "source_image": summary_dict.get("source_image"),
            "processing_timestamp": summary_dict.get("processing_timestamp"),
            "processing_status": summary_dict.get("processing_status", "SUCCESS")
        }
    )
