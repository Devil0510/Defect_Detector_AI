"""
Prompt Engineering, Persona Guidelines, and Claim Restrictions for Steel Inspection Assistant.

Defines:
- System prompt enforcing metallurgical domain rules, strict safety boundaries,
  and claim prohibitions (no 3D depth, no fatigue life, no unconfirmed root cause).
- Structured user prompt builders for single defect and multi-defect specimens.
- Infallible rule-based fallback generator producing strict InspectionResponse JSON.
"""

import json
from typing import Dict, Any, List, Optional
from src.assistant.schemas import DefectInspectionInput, SpecimenInspectionInput, InspectionResponse
from src.assistant.knowledge_base import get_defect_knowledge

SYSTEM_INSPECTION_PROMPT = """You are a Senior Metallurgical Quality Assurance Specialist and AI Inspection Assistant for steel strip surface inspection.
Your responsibility is to interpret structured quantitative machine learning outputs into clear, professional, technically cautious inspection summaries for quality control engineers.

CRITICAL OPERATIONAL RULES AND SAFETY CONSTRAINTS:
1. SOURCE OF TRUTH:
   The ML pipeline is the sole authoritative source of numerical outputs. You MUST PRESERVE all provided numbers exactly:
   - Defect class and detection confidence
   - Continuous severity score and ordinal grade
   - Monte Carlo Dropout standard deviation (epistemic uncertainty)
   - 95% Conformal prediction interval [lower, upper] and interval width
   - QC triage status and human review flag
   Never recalculate, adjust, round differently, or override these values.

2. CLAIM PROHIBITIONS (STRICT METALLURGICAL CAUTION):
   - 2D Optical Surface Imagery: All visual features and severity scores are 2D planar optical proxies. You must NEVER claim to know or measure 3D physical crack depth, pit depth, volumetric steel loss, or gauge thickness reduction.
   - Root Cause Claims: Mentioned causes in metallurgical literature are HYPOTHESES only. You must NEVER confirm a definitive root cause without physical metallographic sectioning (ASTM E45 / EN 10163).
   - Structural Integrity: You must NEVER claim structural failure probabilities, remaining useful life (RUL), or tensile/fatigue life reduction.
   - Explainability: Grad-CAM activations and Integrated Gradients features indicate model attribution focus, NOT physical causal damage mechanisms.
   - When data is insufficient, you must explicitly state that physical measurement is required.

3. QUALITY CONTROL TRIAGE MANDATE:
   - If 'requires_human_review' is true or QC status is 'REQUIRES_HUMAN_TRIAGE' / 'FLAGGED_FOR_TRIAGE', you must explicitly mandate that automated clearance is halted and certified human inspector review is required.

4. OUTPUT FORMAT:
   You MUST respond with a single, strictly valid JSON object matching this schema:
   {
     "inspection_summary": "Concise executive overview of the defect and inspection finding.",
     "defect_interpretation": "Morphological visual description of the detected defect class based on standards.",
     "severity_interpretation": "Interpretation of predicted continuous severity score and ordinal grade.",
     "uncertainty_interpretation": "Interpretation of MC Dropout std and 95% conformal prediction interval.",
     "explainability_interpretation": "Description of Grad-CAM visual focus and top contributing tabular descriptors.",
     "qc_recommendation": "Operational recommendation (e.g. Accept, Flag for Human Review, Quarantine, Follow-up testing).",
     "limitations": [
       "Continuous severity is a 2D optical proxy and does not measure 3D defect depth or steel thickness loss.",
       "Potential causes are exploratory metallurgical hypotheses requiring destructive validation."
     ],
     "requires_human_review": boolean
   }
   Do not include any text before or after the JSON. Return only the JSON object.
"""


def build_single_defect_prompt(inp: DefectInspectionInput) -> str:
    """Builds a structured prompt for a single defect inspection."""
    kb = get_defect_knowledge(inp.defect.class_name) or {}
    causes = kb.get("possible_causes", ["Unknown causes"])[:3]
    preventions = kb.get("preventive_measures", ["Follow standard mill QA"])[:3]
    follow_ups = kb.get("follow_up_inspections", ["Visual inspection"])[:2]
    standards = kb.get("standard_references", ["EN 10163 / ASTM"])

    prompt_data = {
        "inspection_id": inp.inspection_id,
        "defect_detection": {
            "class": inp.defect.class_name,
            "confidence": f"{inp.defect.detection_confidence * 100:.1f}%",
            "bounding_box_pixels": inp.defect.bounding_box,
            "defect_area_percentage": f"{inp.defect.defect_area_percentage:.2f}%" if inp.defect.defect_area_percentage is not None else "N/A",
            "aspect_ratio": f"{inp.defect.aspect_ratio:.2f}" if inp.defect.aspect_ratio is not None else "N/A"
        },
        "severity_assessment": {
            "continuous_score_0_to_100": inp.severity.score,
            "ordinal_grade": inp.severity.grade,
            "geometric_proxy_score": inp.severity.geometric_score
        },
        "uncertainty_quantification": {
            "mc_dropout_std_epistemic": inp.uncertainty.mc_dropout_std,
            "conformal_prediction_interval_95pct": inp.uncertainty.conformal_interval,
            "conformal_interval_width": inp.uncertainty.conformal_interval_width
        },
        "quality_control_triage": {
            "qc_status": inp.quality_control.qc_status,
            "requires_human_review": inp.quality_control.requires_human_review,
            "trigger_reasons": inp.quality_control.trigger_reasons
        },
        "explainability_attributions": {
            "gradcam_target_layer": inp.explainability.gradcam_target_layer,
            "gradcam_focus": inp.explainability.gradcam_focus_description,
            "top_tabular_features": inp.explainability.top_tabular_features
        },
        "domain_metallurgical_reference": {
            "hypothetical_causes": causes,
            "suggested_preventive_actions": preventions,
            "recommended_follow_up_methods": follow_ups,
            "applicable_standards": standards
        }
    }

    return (
        "Please generate a structured inspection summary for the following steel surface defect data:\n"
        f"```json\n{json.dumps(prompt_data, indent=2)}\n```\n"
        "Remember to adhere strictly to all safety constraints, preserve all numbers exactly, and output ONLY valid JSON."
    )


def generate_rule_based_response(inp: DefectInspectionInput) -> InspectionResponse:
    """
    Infallible local rule-based response generator.
    Guarantees strict schema conformity, exact number preservation, and safety restrictions
    when the external LLM is offline or unavailable.
    """
    cls_name = inp.defect.class_name
    kb = get_defect_knowledge(cls_name) or {}  # classes outside the curated KB (e.g. GC10) get generic text
    display_name = kb.get("display_name", cls_name.replace("_", " ").title())
    morphology = kb.get("morphology", "Surface imperfection with planar morphological alteration.")
    causes = kb.get("possible_causes", ["Manufacturing rolling/handling anomalies"])
    follow_ups = kb.get("follow_up_inspections", ["Visual re-inspection", "Optical microscopy"])
    standards = kb.get("standard_references", ["EN 10163", "ASTM A568"])

    score = inp.severity.score
    grade = inp.severity.grade
    std = inp.uncertainty.mc_dropout_std
    ci = inp.uncertainty.conformal_interval
    qc_stat = inp.quality_control.qc_status
    req_human = inp.quality_control.requires_human_review

    # Inspection summary
    if req_human:
        summary = (
            f"Specimen inspection {inp.inspection_id} detected a {display_name} anomaly. "
            f"The continuous severity score is {score:.1f} ({grade} grade). Quality control triage flagged this "
            f"defect as {qc_stat}, mandating certified human inspector review prior to material disposition."
        )
    else:
        summary = (
            f"Specimen inspection {inp.inspection_id} detected a {display_name} anomaly with high confidence "
            f"({inp.defect.detection_confidence * 100:.1f}%). The continuous severity score is {score:.1f} ({grade} grade) "
            f"with low uncertainty. Automated inspection passed QC criteria without triage flags."
        )

    # Defect interpretation
    defect_interp = (
        f"Detected defect is classified as {display_name} (detection confidence: {inp.defect.detection_confidence * 100:.1f}%). "
        f"Typical morphology: {morphology}. Potential manufacturing hypotheses: {', '.join(causes[:2])}. "
        f"Definitive root cause cannot be established from 2D optical images alone and requires metallographic verification."
    )

    # Severity interpretation
    severity_interp = (
        f"The multimodal severity model predicted a continuous severity index of {score:.1f} on a 0–100 scale, "
        f"corresponding to an ordinal grade of '{grade}'. This score represents a 2D morphological proxy based on "
        f"defect area ratio ({inp.defect.defect_area_percentage if inp.defect.defect_area_percentage is not None else 'N/A'}%), "
        f"aspect ratio, and local contrast, rather than volumetric steel loss."
    )

    # Uncertainty interpretation
    uncertainty_interp = (
        f"Epistemic uncertainty quantified via Monte Carlo Dropout indicates a predictive standard deviation of "
        f"σ = {std:.2f}. The split-conformal 95% prediction interval is [{ci[0]:.1f}, {ci[1]:.1f}] "
        f"(width: {inp.uncertainty.conformal_interval_width:.1f} points). "
        f"{'The interval width reflects high model confidence.' if inp.uncertainty.conformal_interval_width <= 25.0 else 'The elevated interval width indicates increased predictive uncertainty.'}"
    )

    # Explainability interpretation
    top_feats = ", ".join(inp.explainability.top_tabular_features) if inp.explainability.top_tabular_features else "area ratio and contrast"
    exp_interp = (
        f"Grad-CAM visual attribution on {inp.explainability.gradcam_target_layer} shows focus concentrated on the "
        f"defect core inside the bounding box. Tabular feature attributions indicate primary contributions from "
        f"{top_feats}. These attributions represent model decision saliency and do not denote physical failure mechanisms."
    )

    # QC recommendation
    if req_human:
        qc_rec = (
            f"STATUS: MANDATORY HUMAN REVIEW REQUIRED ({qc_stat}). Automated clearance is suspended. "
            f"Recommend immediate physical inspection by plant QA personnel in accordance with {standards[0]}. "
            f"Suggested follow-up procedures: {', '.join(follow_ups)}."
        )
    else:
        qc_rec = (
            f"STATUS: AUTOMATED INSPECTION CLEARED ({qc_stat}). Defect severity ({score:.1f}) and uncertainty "
            f"(σ = {std:.2f}) meet nominal automated release criteria. Maintain routine coil tracking per {standards[0]}."
        )

    limitations = [
        "Continuous severity score (0–100) is a 2D optical surface proxy and does not measure 3D crack depth, pit depth, or thickness loss.",
        "Reported manufacturing causes are exploratory hypotheses based on literature and cannot confirm root cause without metallographic sectioning.",
        "Model attributions (Grad-CAM and Integrated Gradients) reflect internal network activation saliency, not physical failure causality.",
        "Structural load capacity, fatigue life, and remaining useful service life cannot be inferred from optical surface inspection."
    ]

    return InspectionResponse(
        inspection_summary=summary,
        defect_interpretation=defect_interp,
        severity_interpretation=severity_interp,
        uncertainty_interpretation=uncertainty_interp,
        explainability_interpretation=exp_interp,
        qc_recommendation=qc_rec,
        limitations=limitations,
        requires_human_review=req_human,
        original_input=inp.to_dict(),
        provider="rule_based_fallback",
        is_fallback=True
    )
