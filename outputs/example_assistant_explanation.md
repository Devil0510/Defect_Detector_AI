# Diagnostic Defect Inspection Report: `single_defect_scratches`

- **Specimen File:** `single_defect_scratches.jpg`
- **Processing Status:** `SUCCESS`
- **Total Anomalies Detected:** **1**
- **Specimen Triage Review Status:** **Automated Inspection Passed (Nominal / Low Uncertainty)**

> [!NOTE]
> **2D Image-Derived Severity Proxy Disclaimer:**
> The reported severity score ($S$) is an exploratory geometric and morphological proxy computed
> from 2D planar pixel metrics (defect area ratio, bounding aspect, intensity contrast, and texture).
> It is **not** a direct measurement of 3D physical crack depth, volumetric steel loss, or ultimate
> structural load-bearing capacity. Verified physical assessment requires calibrated depth gauges
> or metallographic sectioning in accordance with standards such as EN 10163 or ASTM E45.

> [!IMPORTANT]
> **Evidence & Ground-Truth Distinction:**
> - **Model Predictions:** Defect localization bounding box, classification label, continuous severity
>   score, ordinal grade, and conformal uncertainty interval.
> - **Verified Facts:** Camera sensor capture, image resolution, and mathematical pixel statistics.
> - **Metallurgical Context:** Listed potential causes are *hypotheses* based on manufacturing literature.
>   They do **not** constitute a confirmed root cause without physical metallurgical investigation.

## 1. Quantitative Detection & Severity Summary

| Defect # | Detected Class | Confidence | Geometric Severity | Neural Severity (±σ) | 95% Conformal CI | Ordinal Grade | QC Triage Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `scratches` | 75.5% | 61.0 | 61.1 (±1.94) | [49.1, 73.1] | **High** | `MODERATE_CONFIDENCE` |

---

## 2. In-Depth Defect Analysis & Metallurgical Context

### Defect #1: `SCRATCHES`
- **Relative Surface Area Impact:** 6.50% of total image surface.
- **Diagnostic Visualization:** `/home/vaseem/PROJECT_DL/outputs/test_batch_output/single_defect_scratches/diagnostics/single_defect_scratches_defect_001_diagnostic.png`
- **Physical Morphology:** Linear, furrow-like surface depressions or score marks, predominantly aligned with the strip rolling or transfer direction.

**Potential Manufacturing Causes (Hypotheses):**
  - Abrasive contact with worn mill entry/exit guide tables or apron plates.
  - Foreign metallic particulate trapped in pinch rolls or bridle rolls.
  - Tension reel slippage during high-speed coiling operations.
  - Inter-wrap friction during coil transport or improper handling tongs.

**Recommended Preventive Countermeasures:**
  - Inspect and regrind or re-align mill table side guides and pass-line aprons.
  - Implement automated roll wiper inspections to prevent abrasive debris accumulation.
  - Optimize coiler tension control loops to eliminate inter-wrap slippage.
  - Ensure nylon or polyurethane buffer sleeves on crane lifting c-hooks.

**Recommended Physical Follow-up Inspections:**
  - Contact stylus profilometry (e.g., ISO 4287 / ISO 13565) to measure groove depth relative to EN 10163 permissible limits.
  - Magnetic particle inspection (MPI) or Eddy Current testing along groove tips to verify absence of notch-induced cracking.
  - Optical cross-section metallography if severe to determine loss of effective plate gauge.

*Applicable Industrial Standards:* EN 10163-2 (Surface Finish of Hot-Rolled Plates - Scratches and Grooves), ASM Handbook Vol 11: Wear Failures and Abrasive Score Marks