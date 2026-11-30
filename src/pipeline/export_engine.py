"""
Inspection Export Engine for Steel Surface Defect Assessment.

Generates:
1. Structured JSON Inspection Reports: Machine-readable, preserving full numerical precision,
   metadata, defect records, uncertainty intervals, QC triage decisions, and disclaimers.
2. Publication-Quality PDF Inspection Reports: Multi-page, formatted reports visualizing
   the specimen image, bounding boxes, defect crops, Grad-CAM overlays, metrics tables,
   LLM assistant summaries, and mandatory scientific disclaimers.
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Tuple, Union

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import get_logger
from src.pipeline.integrated_inference import IntegratedInspectionResult, DefectInspectionRecord

logger = get_logger("pipeline.export_engine")

SCIENTIFIC_DISCLAIMERS = [
    "2D Morphological Severity Proxy: Continuous severity (0–100) is an exploratory proxy derived from planar pixel statistics (area ratio, aspect, contrast) and does NOT measure 3D physical crack depth, pit depth, or plate thickness loss.",
    "Epistemic Uncertainty: Monte Carlo Dropout predictive standard deviation (σ, N=25) quantifies model parameter uncertainty and does NOT denote direct physical structural failure probability.",
    "Split-Conformal Prediction: Conformal intervals guarantee 95% marginal coverage under exchangeability with clean calibration data; coverage guarantees do not automatically hold under uncalibrated out-of-distribution shifts.",
    "Explainability vs Causality: Grad-CAM saliency heatmaps indicate internal neural network activation attributions conditional on tabular features; they do NOT denote physical defect segmentation masks or metallurgical damage mechanisms.",
    "Metallurgical Root Cause: Potential manufacturing causes are literature hypotheses (EN 10163 / ASTM E45); confirmed root cause requires destructive cross-sectional metallographic examination by certified plant personnel."
]


def export_inspection_json(
    result: IntegratedInspectionResult,
    output_path: Union[str, Path]
) -> Path:
    """
    Exports complete inspection results into a structured, validated JSON file.
    Preserves all numerical outputs, coordinates, uncertainty bounds, and metadata.
    """
    out_p = Path(output_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Defect class frequency distribution
    class_dist: Dict[str, int] = {}
    for d in result.defects:
        cls = d.predicted_class
        class_dist[cls] = class_dist.get(cls, 0) + 1

    defects_data = []
    for d in result.defects:
        defect_dict = {
            "defect_id": d.defect_id,
            "defect_index": d.defect_index,
            "predicted_class": d.predicted_class,
            "detector_confidence": round(float(d.detector_confidence), 4),
            "bounding_box": [round(float(x), 2) for x in d.bounding_box],
            "morphological_features": {
                "defect_area_px": round(float(d.defect_area_px), 1),
                "defect_area_percentage": round(float(d.defect_area_percentage), 3),
                "aspect_ratio": round(float(d.aspect_ratio), 2),
                "circularity": round(float(d.circularity), 3),
                "local_contrast": round(float(d.local_contrast), 4),
                "glcm_contrast": round(float(d.glcm_contrast), 4)
            },
            "severity_assessment": {
                "geometric_proxy_score": round(float(d.geometric_severity), 2),
                "geometric_grade": d.geometric_severity_grade,
                "multimodal_severity_score": round(float(d.severity_score), 2),
                "ordinal_severity_grade": d.severity_grade,
                "model_architecture": "Multimodal Fusion (EfficientNetV2-S + 38-D Tabular)"
            },
            "uncertainty_quantification": {
                "mc_dropout_passes": 25,
                "epistemic_standard_deviation": round(float(d.mc_dropout_std), 3),
                "conformal_prediction_interval_95pct": [round(float(x), 2) for x in d.conformal_interval],
                "conformal_interval_width": round(float(d.conformal_interval_width), 2),
                "marginal_coverage_nominal": 0.95
            },
            "quality_control_triage": {
                "qc_status": d.qc_status,
                "requires_human_triage": d.requires_human_triage
            },
            "explainability": {
                "gradcam_target_layer": "visual_backbone.7 (1280-D, 7x7)",
                "diagnostic_report_available": bool(d.diagnostic_report_path),
                "diagnostic_report_path": d.diagnostic_report_path or "N/A"
            }
        }

        if d.assistant_response is not None:
            defect_dict["llm_inspection_assistant"] = d.assistant_response.to_dict()
        else:
            defect_dict["llm_inspection_assistant"] = {
                "status": "NOT_REQUESTED_OR_SKIPPED",
                "provider": "NONE"
            }

        defects_data.append(defect_dict)

    export_payload = {
        "report_type": "Steel Surface Defect Inspection Report",
        "manifest_version": "1.0.0-final",
        "generated_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "specimen_overview": {
            "specimen_id": result.specimen_id,
            "source_image": result.source_image_path or "IN_MEMORY",
            "image_shape": result.image_shape,
            "processing_status": result.processing_status,
            "total_defects_detected": result.total_defects_detected,
            "defect_class_distribution": class_dist,
            "overall_qc_status": result.overall_qc_status,
            "requires_human_inspection": result.requires_human_inspection,
            "error_message": result.error_message
        },
        "defects": defects_data,
        "scientific_disclaimers_and_limitations": SCIENTIFIC_DISCLAIMERS
    }

    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(export_payload, f, indent=2)

    logger.info(f"Exported structured JSON inspection report to: {out_p}")
    return out_p


def export_inspection_pdf(
    result: IntegratedInspectionResult,
    output_path: Union[str, Path],
    image_bgr: Optional[np.ndarray] = None
) -> Path:
    """
    Generates a professional, multi-page PDF inspection report.
    - Page 1: Executive Overview, Defect Detection Map, and Quantitative Metrics Table
    - Page 2: Defect-by-Defect Visual Diagnostics & Grad-CAM Heatmaps
    - Page 3: AI Metallurgical Assistant Interpretation & Mandatory Disclaimers
    """
    out_p = Path(output_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Load image if not directly provided
    if image_bgr is None and result.source_image_path and Path(result.source_image_path).exists():
        image_bgr = cv2.imread(result.source_image_path)

    with PdfPages(out_p) as pdf:
        # =====================================================================
        # PAGE 1: Overview, Image Detection Map, and Metrics Table
        # =====================================================================
        fig1 = plt.figure(figsize=(8.5, 11), dpi=200)
        fig1.patch.set_facecolor("#ffffff")

        # Header Title
        fig1.text(0.5, 0.96, "AI-BASED STEEL DEFECT INSPECTION REPORT", ha="center", va="top", fontsize=15, fontweight="bold", color="#1e293b")
        fig1.text(0.5, 0.935, "Multimodal Severity Estimation, Split-Conformal Uncertainty & Explainability", ha="center", va="top", fontsize=9, color="#64748b")
        fig1.add_artist(Line2D([0.08, 0.92], [0.92, 0.92], color="#cbd5e1", lw=1.5, transform=fig1.transFigure))

        # Specimen Metadata Box
        meta_text = (
            f"Specimen ID: {result.specimen_id}    |    "
            f"Timestamp (UTC): {result.processing_timestamp[:19]}    |    "
            f"Status: {result.processing_status}\n"
            f"Total Defects Detected: {result.total_defects_detected}    |    "
            f"QC Triage Status: {result.overall_qc_status}    |    "
            f"Human Review Required: {'YES (MANDATORY)' if result.requires_human_inspection else 'NO (CLEARED)'}"
        )
        box_color = "#fee2e2" if result.requires_human_inspection else "#dcfce7"
        text_color = "#991b1b" if result.requires_human_inspection else "#166534"
        fig1.text(0.5, 0.885, meta_text, ha="center", va="center", fontsize=8.5, fontweight="semibold", color=text_color,
                  bbox=dict(boxstyle="round,pad=0.6", facecolor=box_color, edgecolor=text_color, lw=1))

        # Visual Detection Map (Original Image + Bounding Boxes)
        ax_img = fig1.add_axes([0.15, 0.52, 0.70, 0.32])
        if image_bgr is not None and image_bgr.size > 0:
            disp_img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).copy()
            ax_img.imshow(disp_img)
            # Draw bounding boxes and tags
            for d in result.defects:
                x1, y1, x2, y2 = d.bounding_box
                rect = Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="#ef4444", facecolor="none")
                ax_img.add_patch(rect)
                ax_img.text(x1, max(0, y1 - 4), f"#{d.defect_index} {d.predicted_class} ({d.detector_confidence*100:.0f}%)",
                            color="#ffffff", fontsize=7.5, fontweight="bold",
                            bbox=dict(boxstyle="square,pad=0.2", facecolor="#ef4444", edgecolor="none"))
            ax_img.set_title("Autonomous Defect Localization & Classification (YOLOv8)", fontsize=10, fontweight="bold", pad=6)
        else:
            ax_img.text(0.5, 0.5, "Image Visual Preview Unavailable", ha="center", va="center", color="#94a3b8")
        ax_img.axis("off")

        # Quantitative Metrics Table
        fig1.text(0.08, 0.47, "Quantitative Defect Assessment Summary", fontsize=11, fontweight="bold", color="#1e293b")
        ax_tbl = fig1.add_axes([0.08, 0.15, 0.84, 0.30])
        ax_tbl.axis("off")

        if result.defects:
            col_labels = ["Defect #", "Class", "Conf.", "Area %", "Severity", "Grade", "MC σ", "95% CI", "QC Status"]
            table_rows = []
            for d in result.defects:
                ci_str = f"[{d.conformal_interval[0]:.1f}, {d.conformal_interval[1]:.1f}]"
                table_rows.append([
                    f"#{d.defect_index}",
                    d.predicted_class,
                    f"{d.detector_confidence*100:.1f}%",
                    f"{d.defect_area_percentage:.2f}%",
                    f"{d.severity_score:.1f}",
                    d.severity_grade,
                    f"{d.mc_dropout_std:.2f}",
                    ci_str,
                    "FLAGGED" if d.requires_human_triage else d.qc_status
                ])

            tbl = ax_tbl.table(cellText=table_rows, colLabels=col_labels, loc="upper center", cellLoc="center")
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(7.5)
            tbl.scale(1.0, 1.4)
            # Style header
            for c in range(len(col_labels)):
                tbl[(0, c)].set_facecolor("#334155")
                tbl[(0, c)].set_text_props(color="#ffffff", weight="bold")
        else:
            ax_tbl.text(0.5, 0.5, "Nominal Steel Surface — No defects detected on this specimen.", ha="center", va="center", fontsize=10, color="#166534")

        # Footer Notice
        fig1.text(0.5, 0.05, "Page 1 of 3  |  AI-Based Steel Surface Inspection System  |  Confidential Research Deliverable", ha="center", fontsize=7.5, color="#94a3b8")
        pdf.savefig(fig1)
        plt.close(fig1)

        # =====================================================================
        # PAGE 2: Defect-by-Defect Diagnostics & Visual Explainability
        # =====================================================================
        fig2 = plt.figure(figsize=(8.5, 11), dpi=200)
        fig2.patch.set_facecolor("#ffffff")

        fig2.text(0.5, 0.96, "DEFECT-BY-DEFECT DIAGNOSTIC EXPLANATIONS", ha="center", va="top", fontsize=14, fontweight="bold", color="#1e293b")
        fig2.text(0.5, 0.935, "Defect Crops, Multimodal Severity Attributions & Uncertainty Bounds", ha="center", va="top", fontsize=9, color="#64748b")
        fig2.add_artist(Line2D([0.08, 0.92], [0.92, 0.92], color="#cbd5e1", lw=1.5, transform=fig2.transFigure))

        # Plot up to 3 defect diagnostics on Page 2
        defects_to_show = result.defects[:3]
        if defects_to_show and image_bgr is not None:
            h_img, w_img = image_bgr.shape[:2]
            y_starts = [0.65, 0.40, 0.15]

            for i, d in enumerate(defects_to_show):
                y_top = y_starts[i]
                x1, y1, x2, y2 = [int(round(c)) for c in d.bounding_box]
                pad = 10
                cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
                cx2, cy2 = min(w_img, x2 + pad), min(h_img, y2 + pad)
                crop = image_bgr[cy1:cy2, cx1:cx2] if (cx2 - cx1) >= 2 and (cy2 - cy1) >= 2 else image_bgr
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

                # Crop Axis
                ax_c = fig2.add_axes([0.10, y_top, 0.22, 0.20])
                ax_c.imshow(crop_rgb)
                ax_c.set_title(f"Defect #{d.defect_index}: {d.predicted_class.upper()}", fontsize=8.5, fontweight="bold")
                ax_c.axis("off")

                # Diagnostic Metrics Text Box
                ax_txt = fig2.add_axes([0.35, y_top, 0.55, 0.20])
                ax_txt.axis("off")

                d_text = (
                    f"Defect Identification: {d.defect_id} (Confidence: {d.detector_confidence*100:.1f}%)\n"
                    f"Bounding Box Coordinates: [X: {x1}..{x2}, Y: {y1}..{y2}]  |  Area: {d.defect_area_px:.0f} px ({d.defect_area_percentage:.2f}%)\n"
                    f"Continuous Severity Score: {d.severity_score:.1f} / 100  |  Ordinal Grade: {d.severity_grade}\n"
                    f"Epistemic Uncertainty: σ = {d.mc_dropout_std:.2f} (MC Dropout N=25)\n"
                    f"Split-Conformal 95% Interval: [{d.conformal_interval[0]:.1f}, {d.conformal_interval[1]:.1f}] (Width: {d.conformal_interval_width:.1f} pts)\n"
                    f"QC Triage Status: {d.qc_status}  |  Action Required: {'MANDATORY HUMAN REVIEW' if d.requires_human_triage else 'Automatic Clearance'}\n"
                    f"Explainability Target: features[7] (Conv2d 1280-D, 7x7 spatial resolution)"
                )
                txt_bg = "#fff1f2" if d.requires_human_triage else "#f8fafc"
                txt_border = "#f43f5e" if d.requires_human_triage else "#cbd5e1"
                ax_txt.text(0.02, 0.5, d_text, va="center", fontsize=7.5, color="#1e293b",
                            bbox=dict(boxstyle="round,pad=0.5", facecolor=txt_bg, edgecolor=txt_border, lw=1))
        else:
            fig2.text(0.5, 0.5, "No individual defect diagnostics to display.", ha="center", fontsize=11, color="#64748b")

        fig2.text(0.5, 0.05, "Page 2 of 3  |  AI-Based Steel Surface Inspection System  |  Confidential Research Deliverable", ha="center", fontsize=7.5, color="#94a3b8")
        pdf.savefig(fig2)
        plt.close(fig2)

        # =====================================================================
        # PAGE 3: AI Metallurgical Inspection Summary & Limitations
        # =====================================================================
        fig3 = plt.figure(figsize=(8.5, 11), dpi=200)
        fig3.patch.set_facecolor("#ffffff")

        fig3.text(0.5, 0.96, "AI METALLURGICAL ASSISTANT & SCIENTIFIC BOUNDARIES", ha="center", va="top", fontsize=14, fontweight="bold", color="#1e293b")
        fig3.text(0.5, 0.935, "Authoritative ML Predictions vs LLM Interpretations & Claim Restrictions", ha="center", va="top", fontsize=9, color="#64748b")
        fig3.add_artist(Line2D([0.08, 0.92], [0.92, 0.92], color="#cbd5e1", lw=1.5, transform=fig3.transFigure))

        # Section 1: AI Assistant Summary
        fig3.text(0.08, 0.89, "1. AI Metallurgical Inspection Summary (DeepSeek-V3 / Local Fallback)", fontsize=10.5, fontweight="bold", color="#1e293b")
        ax_llm = fig3.add_axes([0.08, 0.54, 0.84, 0.33])
        ax_llm.axis("off")

        llm_text = ""
        first_defect = result.defects[0] if result.defects else None
        if first_defect and first_defect.assistant_response:
            resp = first_defect.assistant_response
            llm_text = (
                f"Executive Summary:\n{resp.inspection_summary}\n\n"
                f"Defect Morphology & Classification:\n{resp.defect_interpretation}\n\n"
                f"Severity & Uncertainty Evaluation:\n{resp.severity_interpretation} {resp.uncertainty_interpretation}\n\n"
                f"Quality Control Recommendation:\n{resp.qc_recommendation}"
            )
        else:
            llm_text = (
                "AI Metallurgical Interpretation was not requested or offline rule-based summary applied.\n\n"
                f"Specimen Status: {result.overall_qc_status}\n"
                f"Total Anomalies: {result.total_defects_detected}\n"
                f"Disposition Recommendation: {'Halt material disposition. Initiate certified physical review.' if result.requires_human_inspection else 'Material clears automated visual criteria. Log for coil tracking.'}"
            )

        ax_llm.text(0.02, 0.5, llm_text, va="center", fontsize=7.5, color="#1e293b", wrap=True,
                    bbox=dict(boxstyle="round,pad=0.6", facecolor="#f1f5f9", edgecolor="#94a3b8", lw=1))

        # Section 2: Mandatory Methodological Limitations & Claim Disclaimers
        fig3.text(0.08, 0.48, "2. Mandatory Scientific Disclaimers & Methodological Boundaries", fontsize=10.5, fontweight="bold", color="#1e293b")
        ax_disc = fig3.add_axes([0.08, 0.12, 0.84, 0.34])
        ax_disc.axis("off")

        disclaimer_lines = []
        for idx, d_text in enumerate(SCIENTIFIC_DISCLAIMERS, start=1):
            disclaimer_lines.append(f"{idx}. {d_text}")
        disclaimer_full = "\n\n".join(disclaimer_lines)

        ax_disc.text(0.02, 0.5, disclaimer_full, va="center", fontsize=7.2, color="#334155",
                     bbox=dict(boxstyle="round,pad=0.6", facecolor="#fef2f2", edgecolor="#f87171", lw=1))

        fig3.text(0.5, 0.05, "Page 3 of 3  |  AI-Based Steel Surface Inspection System  |  Confidential Research Deliverable", ha="center", fontsize=7.5, color="#94a3b8")
        pdf.savefig(fig3)
        plt.close(fig3)

    logger.info(f"Exported publication PDF inspection report to: {out_p}")
    return out_p
