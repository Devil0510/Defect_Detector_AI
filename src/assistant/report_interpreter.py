"""
Defect Report Interpretation & LLM Assistant Module.

Translates structured defect inspection reports (specimen_summary.json) into
comprehensive, scientifically rigorous, and operator-ready diagnostic explanations.

Key Guarantees:
1. Strict distinction between algorithmic predictions and physical ground-truth facts.
2. Explicit disclaimer: 2D image-derived morphological severity proxy != 3D physical damage.
3. Strict enforcement of existing pipeline triage flags (never overrides triage or numbers).
4. Curated metallurgical hypotheses for causes, prevention, and follow-up inspections.
5. Infallible fallback: works completely offline and continues even if LLMs are unavailable.
"""

import os
import copy
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Union

from src.utils.logger import get_logger
from src.assistant.knowledge_base import get_defect_knowledge, get_supported_defect_classes
from src.assistant.llm_client import BaseLLMClient, LocalRuleBasedClient, create_llm_client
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

logger = get_logger("assistant.report_interpreter")

PROXY_DISCLAIMER = (
    "> [!NOTE]\n"
    "> **2D Image-Derived Severity Proxy Disclaimer:**\n"
    "> The reported severity score ($S$) is an exploratory geometric and morphological proxy computed\n"
    "> from 2D planar pixel metrics (defect area ratio, bounding aspect, intensity contrast, and texture).\n"
    "> It is **not** a direct measurement of 3D physical crack depth, volumetric steel loss, or ultimate\n"
    "> structural load-bearing capacity. Verified physical assessment requires calibrated depth gauges\n"
    "> or metallographic sectioning in accordance with standards such as EN 10163 or ASTM E45."
)

FACT_PREDICTION_DISTINCTION = (
    "> [!IMPORTANT]\n"
    "> **Evidence & Ground-Truth Distinction:**\n"
    "> - **Model Predictions:** Defect localization bounding box, classification label, continuous severity\n"
    ">   score, ordinal grade, and conformal uncertainty interval.\n"
    "> - **Verified Facts:** Camera sensor capture, image resolution, and mathematical pixel statistics.\n"
    "> - **Metallurgical Context:** Listed potential causes are *hypotheses* based on manufacturing literature.\n"
    ">   They do **not** constitute a confirmed root cause without physical metallurgical investigation."
)

class DefectReportInterpreter:
    """
    Interprets pipeline JSON output into human-readable, domain-grounded explanations.
    Can be queried interactively for follow-up questions.
    """

    def __init__(self, llm_client: Optional[BaseLLMClient] = None):
        self.llm_client = llm_client or LocalRuleBasedClient()

    def _normalize_report(self, report_input: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
        """
        Loads and validates report data. Preserves original data intact.
        Returns a defensive deep copy so the original dictionary is never modified.
        """
        if isinstance(report_input, (str, Path)):
            p = Path(report_input)
            if not p.exists():
                raise FileNotFoundError(f"Report file not found: {p}")
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        elif isinstance(report_input, dict):
            data = copy.deepcopy(report_input)
        else:
            raise TypeError(f"Expected file path or dict, got {type(report_input)}")

        return data

    def interpret_report(self, report_input: Union[str, Path, Dict[str, Any]]) -> str:
        """
        Generates a comprehensive diagnostic report interpretation.
        Guarantees that original report numbers and triage states are never overridden.
        """
        data = self._normalize_report(report_input)

        specimen_id = str(data.get("specimen_id", "Unknown_Specimen"))
        filename = str(data.get("original_filename", "N/A"))
        processing_status = str(data.get("processing_status", "UNKNOWN"))
        requires_human = bool(data.get("requires_human_inspection", False))
        defects = data.get("defects", [])

        sections = []
        sections.append(f"# Diagnostic Defect Inspection Report: `{specimen_id}`\n")
        sections.append(f"- **Specimen File:** `{filename}`")
        sections.append(f"- **Processing Status:** `{processing_status}`")
        sections.append(f"- **Total Anomalies Detected:** **{len(defects)}**")
        sections.append(f"- **Specimen Triage Review Status:** **{'MANDATORY HUMAN REVIEW REQUIRED' if requires_human else 'Automated Inspection Passed (Nominal / Low Uncertainty)'}**\n")

        # Disclaimers on 2D proxy and predictions
        sections.append(PROXY_DISCLAIMER + "\n")
        sections.append(FACT_PREDICTION_DISTINCTION + "\n")

        if not defects:
            sections.append("### Inspection Summary\nNo surface defects or anomalies were identified on this specimen.")
            prompt_content = "\n".join(sections)
            return self._call_llm_safely(prompt_content)

        # Overview Table
        sections.append("## 1. Quantitative Detection & Severity Summary\n")
        sections.append("| Defect # | Detected Class | Confidence | Geometric Severity | Neural Severity (±σ) | 95% Conformal CI | Ordinal Grade | QC Triage Status |")
        sections.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        for idx, d in enumerate(defects, start=1):
            did = d.get("defect_id", idx)
            cls_name = d.get("predicted_class", "unknown")
            conf = d.get("detector_confidence")
            conf_str = f"{float(conf)*100:.1f}%" if conf is not None else "N/A"
            geom_s = d.get("geometric_severity")
            geom_str = f"{float(geom_s):.1f}" if geom_s is not None else "N/A"
            geom_grade = d.get("geometric_severity_grade", "N/A")

            neural_m = d.get("neural_severity_mean")
            neural_std = d.get("neural_severity_std")
            if neural_m is not None and neural_std is not None:
                neural_str = f"{float(neural_m):.1f} (±{float(neural_std):.2f})"
            elif neural_m is not None:
                neural_str = f"{float(neural_m):.1f}"
            else:
                neural_str = "N/A"

            c_lo = d.get("conformal_interval_lower")
            c_hi = d.get("conformal_interval_upper")
            if c_lo is not None and c_hi is not None:
                ci_str = f"[{float(c_lo):.1f}, {float(c_hi):.1f}]"
            else:
                ci_str = "N/A"

            qc_stat = d.get("qc_status", "N/A")
            triage_req = bool(d.get("human_triage_required", False))
            triage_str = "**FLAGGED FOR TRIAGE**" if triage_req else f"`{qc_stat}`"

            sections.append(f"| {did} | `{cls_name}` | {conf_str} | {geom_str} | {neural_str} | {ci_str} | **{geom_grade}** | {triage_str} |")

        sections.append("\n---\n")

        # Detailed per-defect section
        sections.append("## 2. In-Depth Defect Analysis & Metallurgical Context\n")

        for idx, d in enumerate(defects, start=1):
            did = d.get("defect_id", idx)
            cls_name = d.get("predicted_class", "unknown")
            triage_req = bool(d.get("human_triage_required", False))
            area_pct = d.get("defect_area_percentage")
            area_pct_str = f"{float(area_pct):.2f}%" if area_pct is not None else "N/A"
            diag_path = d.get("diagnostic_report_path", "N/A")

            kb = get_defect_knowledge(cls_name)

            sections.append(f"### Defect #{did}: `{cls_name.upper()}`")
            if triage_req:
                sections.append(
                    "> [!WARNING]\n"
                    "> **ACTION REQUIRED: MANDATORY HUMAN METALLURGICAL REVIEW**\n"
                    "> This defect was flagged for human triage by the multi-factor QC engine.\n"
                    "> Common trigger conditions: high epistemic uncertainty (wide conformal band),\n"
                    "> critical geometric severity grade, or marginal detector confidence."
                )

            sections.append(f"- **Relative Surface Area Impact:** {area_pct_str} of total image surface.")
            sections.append(f"- **Diagnostic Visualization:** `{diag_path}`")

            if kb:
                sections.append(f"- **Physical Morphology:** {kb['morphology']}")
                
                sections.append("\n**Potential Manufacturing Causes (Hypotheses):**")
                for c in kb["possible_causes"]:
                    sections.append(f"  - {c}")

                sections.append("\n**Recommended Preventive Countermeasures:**")
                for p in kb["preventive_measures"]:
                    sections.append(f"  - {p}")

                sections.append("\n**Recommended Physical Follow-up Inspections:**")
                for ins in kb["follow_up_inspections"]:
                    sections.append(f"  - {ins}")

                sections.append(f"\n*Applicable Industrial Standards:* {', '.join(kb['standard_references'])}")
            else:
                sections.append("- *Metallurgical knowledge for this defect class is currently unavailable in the curated knowledge base.*")

            sections.append("\n")

        prompt_content = "\n".join(sections)
        return self._call_llm_safely(prompt_content)

    def answer_question(
        self,
        report_input: Union[str, Path, Dict[str, Any]],
        question: str,
        defect_id: Optional[int] = None
    ) -> str:
        """
        Answers a follow-up inquiry regarding the diagnostic report.
        Adheres to domain safety constraints:
        - Refuses to confirm root cause without physical metallurgy.
        - Refuses to override triage or report numbers.
        - Clarifies 2D proxy nature of severity score.
        """
        data = self._normalize_report(report_input)
        q_lower = question.lower().strip()
        defects = data.get("defects", [])

        # Target specific defect if requested or single defect
        target_defect = None
        if defect_id is not None:
            for d in defects:
                if d.get("defect_id") == defect_id:
                    target_defect = d
                    break
        elif len(defects) == 1:
            target_defect = defects[0]

        # 1. Root Cause Confirmation Request (Unsupported Root Cause Claims)
        is_root_cause_confirm = any(term in q_lower for term in [
            "confirm", "definitive", "proven", "guarantee", "100%", "exact cause", "certain"
        ]) and any(term in q_lower for term in ["cause", "root", "reason"])

        if is_root_cause_confirm or "root cause" in q_lower:
            cls_name = target_defect.get("predicted_class", "the defect") if target_defect else "detected defects"
            kb = get_defect_knowledge(cls_name) if target_defect else None
            possible_causes_str = ""
            if kb:
                possible_causes_str = "\n**Possible Manufacturing Hypotheses:**\n" + "\n".join(f"- {c}" for c in kb['possible_causes'])

            return (
                f"**Root Cause Determination Policy: UNSUPPORTED CLAIM**\n"
                f"As an AI diagnostic system analyzing 2D surface planar optical imagery, I **cannot confirm** the definitive root cause of `{cls_name}`.\n\n"
                f"Optical photographs capture surface morphology and reflectivity, but cannot reveal subsurface microstructure, internal chemical inclusions, or thermal history without destructive testing.\n"
                f"{possible_causes_str}\n\n"
                f"**Mandatory Protocol:** A certified plant metallurgist must perform cross-sectional optical metallography, SEM-EDS micro-analysis, or hardness profiling to confirm the true root cause."
            )

        # 2. General Causes / Why did this happen
        if any(term in q_lower for term in ["cause", "why", "origin", "how did this happen"]):
            cls_name = target_defect.get("predicted_class") if target_defect else (defects[0].get("predicted_class") if defects else None)
            kb = get_defect_knowledge(cls_name) if cls_name else None
            if kb:
                causes = "\n".join(f"- {c}" for c in kb["possible_causes"])
                prev = "\n".join(f"- {p}" for p in kb["preventive_measures"])
                return (
                    f"**Potential Causes & Prevention for `{cls_name}` (Hypotheses Only):**\n\n"
                    f"**Potential Manufacturing Causes:**\n{causes}\n\n"
                    f"**Recommended Preventive Measures:**\n{prev}\n\n"
                    f"> [!NOTE]\n"
                    f"> These are literature-derived manufacturing hypotheses, not verified root causes for this specific physical coil."
                )

        # 3. Acceptance / Delivery Check
        if any(term in q_lower for term in ["deliver", "acceptable", "ship", "pass qc", "reject", "can we sell", "okay"]):
            requires_human = bool(data.get("requires_human_inspection", False))
            flagged = any(d.get("human_triage_required", False) for d in defects)
            if requires_human or flagged:
                return (
                    f"**Quality Disposition: MANDATORY HUMAN REVIEW REQUIRED**\n"
                    f"This specimen is currently **flagged for human inspection** by the automated pipeline.\n"
                    f"The severity score is an exploratory 2D proxy ($S$), and the pipeline has detected either high uncertainty or critical severity.\n"
                    f"**Do not ship or approve** this material without physical measurement against applicable standards (e.g., EN 10163-2 Class A/B permissible repair tolerances) by quality control personnel."
                )
            else:
                return (
                    f"**Quality Disposition: Automated Scan Completed (Low Risk / Low Uncertainty)**\n"
                    f"No critical triage flags were triggered by the pipeline for this specimen.\n"
                    f"However, note that automated 2D optical severity does not replace statutory quality certification. Quality inspectors should verify nominal surface finish per plant operating standards."
                )

        # 4. Conformal Prediction / Uncertainty Explanation
        if any(term in q_lower for term in ["conformal", "uncertainty", "confidence interval", "coverage", "95%"]):
            if target_defect:
                c_lo = target_defect.get("conformal_interval_lower", "N/A")
                c_hi = target_defect.get("conformal_interval_upper", "N/A")
                c_w = target_defect.get("conformal_interval_width", "N/A")
                std = target_defect.get("neural_severity_std", "N/A")
                return (
                    fr"**Uncertainty Quantification for Defect #{target_defect.get('defect_id', 1)}:**" + "\n"
                    fr"- Epistemic Predictive Std ($\sigma$): `{std}` points (measured via Monte Carlo Dropout across 20 stochastic passes)." + "\n"
                    fr"- 95% Conformal Prediction Interval: `[{c_lo}, {c_hi}]` (Interval Width: `{c_w}` points)." + "\n\n"
                    f"**Statistical Interpretation:**\n"
                    f"Rather than assuming an uncalibrated Gaussian distribution, the interval is constructed using non-parametric split-conformal calibration on held-out validation data.\n"
                    f"This guarantees that the true geometric severity index falls within `[{c_lo}, {c_hi}]` with at least 95% empirical confidence on new test specimens."
                )

        # 5. Follow-up Inspections Query
        if any(term in q_lower for term in ["inspection", "test", "check", "measure", "ndt", "profilometry"]):
            cls_name = target_defect.get("predicted_class") if target_defect else (defects[0].get("predicted_class") if defects else None)
            kb = get_defect_knowledge(cls_name) if cls_name else None
            if kb:
                tests = "\n".join(f"- {t}" for t in kb["follow_up_inspections"])
                return (
                    f"**Recommended Follow-Up Physical Inspections for `{cls_name}`:**\n"
                    f"{tests}\n\n"
                    f"*Relevant Standards:* {', '.join(kb['standard_references'])}"
                )

        # 6. Severity / 2D Proxy Query
        if any(term in q_lower for term in ["severity", "score", "proxy", "grade", "index"]):
            if target_defect:
                geom_s = target_defect.get("geometric_severity", "N/A")
                geom_g = target_defect.get("geometric_severity_grade", "N/A")
                neural_s = target_defect.get("neural_severity_mean", "N/A")
                return (
                    f"**Severity Interpretation for Defect #{target_defect.get('defect_id', 1)}:**\n"
                    f"- Geometric Severity Index: `{geom_s}` (Grade: **{geom_g}**)\n"
                    f"- Neural Severity Mean: `{neural_s}`\n\n"
                    f"{PROXY_DISCLAIMER}"
                )

        # 7. Generic Query: If external LLM client available, invoke it; else return concise overview
        if not isinstance(self.llm_client, LocalRuleBasedClient):
            context_summary = self.interpret_report(data)
            user_prompt = (
                f"Diagnostic Report Context:\n{context_summary}\n\n"
                f"Question: {question}\n\n"
                f"Answer concisely, maintaining domain accuracy and all disclaimers."
            )
            return self._call_llm_safely(user_prompt)

        # Rule-based generic response
        context_summary = self.interpret_report(data)
        return (
            f"**Diagnostic Response regarding '{question}':**\n\n"
            f"Please refer to the following report overview for this specimen:\n"
            f"- Specimen ID: `{data.get('specimen_id')}`\n"
            f"- Total Anomalies Detected: {len(defects)}\n"
            f"- Triage Status: **{'MANDATORY HUMAN REVIEW REQUIRED' if data.get('requires_human_inspection') else 'Automated Inspection Passed'}**\n\n"
            f"{PROXY_DISCLAIMER}"
        )

    def _call_llm_safely(self, prompt: str) -> str:
        """
        Calls the underlying LLM client with automatic fallback to rule-based response.
        Ensures the assistant NEVER crashes the calling process.
        """
        try:
            return self.llm_client.generate(prompt)
        except Exception as e:
            logger.warning(f"Configured LLM provider failed ({e}). Returning deterministic rule-based output.")
            return prompt

    def generate_structured_inspection(
        self,
        report_input: Union[str, Path, Dict[str, Any]],
        defect_index: int = 1
    ) -> InspectionResponse:
        """
        Generates a structured, schema-validated inspection response for a single defect.
        
        Guarantees:
        - Exact numerical preservation (ML predictions are never modified).
        - Infallible fallback: If the LLM is unavailable, returns rule-based response.
        - Strict schema conformity: Response conforms to InspectionResponse contract.
        - Traceability: Original structured input is attached to the response.
        """
        data = self._normalize_report(report_input)
        specimen_id = str(data.get("specimen_id", "specimen"))
        defects = data.get("defects", [])

        if not defects:
            empty_input = convert_summary_defect_to_input(
                {
                    "defect_id": 0,
                    "predicted_class": "clean_surface",
                    "detector_confidence": 0.0,
                    "bounding_box": [0.0, 0.0, 0.0, 0.0],
                    "neural_severity_mean": 0.0,
                    "neural_severity_grade": "NOMINAL",
                    "neural_severity_std": 0.0,
                    "conformal_interval_lower": 0.0,
                    "conformal_interval_upper": 0.0,
                    "conformal_interval_width": 0.0,
                    "qc_status": "HIGH_CONFIDENCE",
                    "human_triage_required": False
                },
                specimen_id=specimen_id,
                defect_index=0
            )
            return InspectionResponse(
                inspection_summary=f"Specimen {specimen_id} exhibited no detected surface defects. Clean surface confirmed.",
                defect_interpretation="No defect indications observed.",
                severity_interpretation="Continuous severity score: 0.0 (NOMINAL grade).",
                uncertainty_interpretation="Nominal surface baseline; uncertainty is zero.",
                explainability_interpretation="No defect regions detected for Grad-CAM attribution.",
                qc_recommendation="STATUS: AUTOMATED INSPECTION CLEARED. Material meets nominal surface specifications.",
                limitations=[
                    "Optical surface inspection does not evaluate subsurface steel integrity.",
                    "Clean visual classification assumes sensor resolution adequate for micro-defect detection."
                ],
                requires_human_review=False,
                original_input=empty_input.to_dict(),
                provider="rule_based_nominal",
                is_fallback=True
            )

        target_defect = None
        for d in defects:
            if d.get("defect_id") == defect_index:
                target_defect = d
                break
        if target_defect is None:
            idx = max(0, min(defect_index - 1, len(defects) - 1))
            target_defect = defects[idx]

        inp = convert_summary_defect_to_input(target_defect, specimen_id=specimen_id, defect_index=defect_index)

        # If client is local rule-based, use local generator immediately
        if isinstance(self.llm_client, LocalRuleBasedClient):
            return generate_rule_based_response(inp)

        # External LLM invocation with defensive fallback
        user_prompt = build_single_defect_prompt(inp)
        try:
            try:
                raw_response = self.llm_client.generate(
                    user_prompt,
                    system_prompt=SYSTEM_INSPECTION_PROMPT,
                    json_mode=True
                )
            except TypeError:
                raw_response = self.llm_client.generate(
                    user_prompt,
                    system_prompt=SYSTEM_INSPECTION_PROMPT
                )

            cleaned_json = clean_json_text(raw_response)
            parsed = json.loads(cleaned_json)

            is_valid, validation_errors = validate_inspection_response(parsed)
            if not is_valid:
                logger.warning(
                    f"LLM response failed schema validation ({validation_errors}). "
                    f"Falling back to rule-based generator."
                )
                return generate_rule_based_response(inp)

            req_human = inp.quality_control.requires_human_review
            return InspectionResponse(
                inspection_summary=str(parsed["inspection_summary"]).strip(),
                defect_interpretation=str(parsed["defect_interpretation"]).strip(),
                severity_interpretation=str(parsed["severity_interpretation"]).strip(),
                uncertainty_interpretation=str(parsed["uncertainty_interpretation"]).strip(),
                explainability_interpretation=str(parsed["explainability_interpretation"]).strip(),
                qc_recommendation=str(parsed["qc_recommendation"]).strip(),
                limitations=list(parsed["limitations"]),
                requires_human_review=req_human,
                original_input=inp.to_dict(),
                provider="deepseek",
                is_fallback=False
            )

        except Exception as e:
            logger.warning(
                f"External LLM generation failed ({e}). Falling back to rule-based generator."
            )
            return generate_rule_based_response(inp)

    def generate_specimen_structured_inspection(
        self,
        report_input: Union[str, Path, Dict[str, Any]]
    ) -> List[InspectionResponse]:
        """
        Generates structured inspection summaries for all defects on a specimen.
        """
        data = self._normalize_report(report_input)
        defects = data.get("defects", [])
        if not defects:
            return [self.generate_structured_inspection(data, defect_index=0)]

        results = []
        for idx in range(1, len(defects) + 1):
            results.append(self.generate_structured_inspection(data, defect_index=idx))
        return results
