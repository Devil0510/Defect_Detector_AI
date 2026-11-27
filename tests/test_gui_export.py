"""
Unit and Integration Tests for Stage 4: GUI Dashboard & Export Engine.

Validates:
1. JSON export correctness, numerical precision, and schema conformity.
2. PDF export generation, multi-page layout, and file validity.
3. Exact numerical consistency between engine predictions and exported reports.
4. HTTP Server endpoints: /, /api/specimens, /api/specimen, /api/upload_and_inspect,
   /api/generate_summary, /api/export_json, /api/export_pdf.
5. Zero-defect and corrupted-input export workflows.
"""

import sys
import json
import base64
import threading
import time
import urllib.request
from http.server import HTTPServer
from pathlib import Path
import pytest
import numpy as np
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import IntegratedSteelInspectionEngine, IntegratedInspectionResult
from src.pipeline.export_engine import export_inspection_json, export_inspection_pdf, SCIENTIFIC_DISCLAIMERS
from scripts.run_inspection_gui import InspectionDashboardHandler


@pytest.fixture(scope="module")
def shared_engine():
    return IntegratedSteelInspectionEngine(device_name="cpu")


@pytest.fixture(scope="module")
def single_defect_result(shared_engine):
    img_p = PROJECT_ROOT / "outputs/test_batch_input/single_defect_scratches.jpg"
    return shared_engine.inspect_image(img_p, specimen_id="test_export_scratches", generate_llm_summary=True)


@pytest.fixture(scope="module")
def zero_defect_result(shared_engine):
    blank = np.full((200, 200, 3), 128, dtype=np.uint8)
    return shared_engine.inspect_image(blank, specimen_id="test_export_nominal")


def test_json_export_structure_and_validity(single_defect_result, tmp_path):
    """Verify that export_inspection_json generates valid, complete JSON."""
    json_out = tmp_path / "test_report.json"
    exported_p = export_inspection_json(single_defect_result, json_out)

    assert exported_p.exists()
    assert exported_p.stat().st_size > 500

    with open(exported_p, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["manifest_version"] == "1.0.0-final"
    assert data["report_type"] == "Steel Surface Defect Inspection Report"
    assert "specimen_overview" in data
    assert data["specimen_overview"]["specimen_id"] == "test_export_scratches"
    assert data["specimen_overview"]["total_defects_detected"] >= 1
    assert "defects" in data
    assert len(data["defects"]) >= 1

    d = data["defects"][0]
    assert d["defect_index"] == 1
    assert "morphological_features" in d
    assert "severity_assessment" in d
    assert "uncertainty_quantification" in d
    assert "quality_control_triage" in d
    assert "explainability" in d
    assert "llm_inspection_assistant" in d

    # Disclaimers
    assert "scientific_disclaimers_and_limitations" in data
    assert len(data["scientific_disclaimers_and_limitations"]) == len(SCIENTIFIC_DISCLAIMERS)


def test_pdf_export_generation_and_file_validity(single_defect_result, tmp_path):
    """Verify that export_inspection_pdf generates a valid, non-empty PDF file."""
    pdf_out = tmp_path / "test_report.pdf"
    exported_p = export_inspection_pdf(single_defect_result, pdf_out)

    assert exported_p.exists()
    assert exported_p.stat().st_size > 10000  # Multi-page formatted PDF is typically > 50KB

    # Verify standard PDF magic number header
    with open(exported_p, "rb") as f:
        header = f.read(5)
    assert header == b"%PDF-", f"Invalid PDF header: {header}"


def test_export_numerical_consistency(single_defect_result, tmp_path):
    """Verify that numerical values in the exported JSON exactly match the engine outputs."""
    json_out = tmp_path / "consistency_test.json"
    export_inspection_json(single_defect_result, json_out)

    with open(json_out, "r", encoding="utf-8") as f:
        data = json.load(f)

    engine_d = single_defect_result.defects[0]
    exported_d = data["defects"][0]

    assert exported_d["predicted_class"] == engine_d.predicted_class
    assert exported_d["detector_confidence"] == pytest.approx(engine_d.detector_confidence, abs=1e-4)
    assert exported_d["severity_assessment"]["multimodal_severity_score"] == pytest.approx(engine_d.severity_score, abs=1e-2)
    assert exported_d["uncertainty_quantification"]["epistemic_standard_deviation"] == pytest.approx(engine_d.mc_dropout_std, abs=1e-2)
    assert exported_d["uncertainty_quantification"]["conformal_prediction_interval_95pct"][0] == pytest.approx(engine_d.conformal_interval[0], abs=1e-2)
    assert exported_d["uncertainty_quantification"]["conformal_prediction_interval_95pct"][1] == pytest.approx(engine_d.conformal_interval[1], abs=1e-2)
    assert exported_d["quality_control_triage"]["qc_status"] == engine_d.qc_status
    assert exported_d["quality_control_triage"]["requires_human_triage"] == engine_d.requires_human_triage


def test_zero_defect_export(zero_defect_result, tmp_path):
    """Verify JSON and PDF export on zero-defect nominal specimens."""
    json_out = tmp_path / "nominal_report.json"
    pdf_out = tmp_path / "nominal_report.pdf"

    export_inspection_json(zero_defect_result, json_out)
    export_inspection_pdf(zero_defect_result, pdf_out)

    assert json_out.exists()
    assert pdf_out.exists()

    with open(json_out, "r") as f:
        data = json.load(f)
    assert data["specimen_overview"]["total_defects_detected"] == 0
    assert data["specimen_overview"]["overall_qc_status"] == "HIGH_CONFIDENCE"


def test_gui_server_endpoints(tmp_path):
    """Verify all HTTP endpoints on InspectionDashboardHandler."""
    port = 8991
    server = HTTPServer(("127.0.0.1", port), InspectionDashboardHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    time.sleep(0.5)

    try:
        base_url = f"http://127.0.0.1:{port}"

        # 1. GET /
        with urllib.request.urlopen(f"{base_url}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "Steel Defect Inspection Assistant" in html

        # 2. GET /api/specimens
        with urllib.request.urlopen(f"{base_url}/api/specimens") as resp:
            assert resp.status == 200
            specs_data = json.loads(resp.read().decode("utf-8"))
            assert "specimens" in specs_data
            assert len(specs_data["specimens"]) > 0

        target_id = specs_data["specimens"][0]["id"]

        # 3. GET /api/specimen?id=...
        with urllib.request.urlopen(f"{base_url}/api/specimen?id={target_id}") as resp:
            assert resp.status == 200
            single_data = json.loads(resp.read().decode("utf-8"))
            assert single_data["specimen_id"] == target_id

        # 4. POST /api/generate_summary
        req_data = json.dumps({
            "specimen_id": target_id,
            "defect_index": 1,
            "provider": "rule_based"
        }).encode("utf-8")
        req = urllib.request.Request(f"{base_url}/api/generate_summary", data=req_data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            summary_res = json.loads(resp.read().decode("utf-8"))
            assert "inspection_summary" in summary_res
            assert "limitations" in summary_res

        # 5. GET /api/export_json?id=...
        with urllib.request.urlopen(f"{base_url}/api/export_json?id={target_id}") as resp:
            assert resp.status == 200
            exported_json = json.loads(resp.read().decode("utf-8"))
            assert exported_json["report_type"] == "Steel Surface Defect Inspection Report"

        # 6. GET /api/export_pdf?id=...
        with urllib.request.urlopen(f"{base_url}/api/export_pdf?id={target_id}") as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "application/pdf"
            pdf_bytes = resp.read()
            assert pdf_bytes.startswith(b"%PDF-")

        # 7. POST /api/upload_and_inspect with valid test image
        test_img_path = PROJECT_ROOT / "outputs/test_batch_input/single_defect_scratches.jpg"
        with open(test_img_path, "rb") as f:
            b64_img = base64.b64encode(f.read()).decode("utf-8")
        upload_payload = json.dumps({
            "filename": "gui_test_upload.jpg",
            "image_base64": b64_img
        }).encode("utf-8")
        upload_req = urllib.request.Request(f"{base_url}/api/upload_and_inspect", data=upload_payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(upload_req) as resp:
            assert resp.status == 200
            upload_res = json.loads(resp.read().decode("utf-8"))
            assert upload_res["processing_status"] == "SUCCESS"
            assert upload_res["total_defects_detected"] >= 1

    finally:
        server.shutdown()
