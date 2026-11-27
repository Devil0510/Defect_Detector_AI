"""
Integration Tests for Multimodal Severity Pipeline.

Tests:
1. Single-image end-to-end inference using multimodal severity model.
2. Production vs Standalone evaluation numerical equivalence down to precision limits.
3. Specimen summary schema validation (multimodal fields, severity grade, QC status) via batch processing.
4. Backward compatibility with legacy severity model types ('efficientnet', 'random_forest').
"""

import sys
import json
import pytest
import numpy as np
import pandas as pd
import torch
import cv2
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.severity.multimodal_fusion import (
    MultimodalSeverityFusionModel,
    FeatureStandardScaler,
    FEATURE_COLS_38
)
from scripts.run_pipeline import (
    load_pipeline_models,
    process_single_image
)
from scripts.batch_analysis import process_batch


@pytest.fixture(scope="module")
def models_multimodal():
    """Loads multimodal pipeline models on CPU."""
    return load_pipeline_models(
        detector_weights="models/detector_yolo.pt",
        severity_model_type="multimodal",
        multimodal_weights="models/multimodal_severity_model.pt",
        multimodal_scaler_path="models/multimodal_feature_scaler.json",
        multimodal_conformal_path="models/multimodal_conformal_calibrator.json",
        multimodal_temperature_path="models/multimodal_temperature_scaler.json",
        device_name="cpu"
    )


def test_multimodal_pipeline_single_image(models_multimodal, tmp_path):
    """Verifies single-image end-to-end multimodal inference and summary records."""
    sample_img = PROJECT_ROOT / "data/raw/NEU-DET/IMAGES/scratches_1.jpg"
    if not sample_img.exists():
        pytest.skip(f"Sample image {sample_img} not found.")

    out_dir = tmp_path / "single_test"
    records = process_single_image(
        image_path=sample_img,
        pipeline_models=models_multimodal,
        output_dir=out_dir
    )

    assert len(records) > 0, "Pipeline should return at least one defect record."
    rec = records[0]

    # Verify multimodal-specific keys
    assert rec["severity_model_type"] == "multimodal"
    assert "neural_severity_mean" in rec
    assert "neural_severity_grade" in rec
    assert "neural_uncertainty_std" in rec
    assert "ci_95_lower" in rec
    assert "ci_95_upper" in rec
    assert "conformal_interval_width" in rec
    assert "qc_status" in rec

    # Verify valid numeric bounds
    assert 0.0 <= rec["neural_severity_mean"] <= 100.0
    assert rec["neural_uncertainty_std"] >= 0.0
    assert rec["conformal_interval_width"] >= 0.0
    assert rec["neural_severity_grade"] in ["Low", "Moderate", "High", "Critical", "NOMINAL"]


def test_batch_specimen_summary_multimodal(tmp_path):
    """Verifies batch execution produces specimen_summary.json containing multimodal fields."""
    in_dir = tmp_path / "batch_in"
    out_dir = tmp_path / "batch_out"
    in_dir.mkdir(parents=True, exist_ok=True)

    # Use existing test image or create synthetic defect image
    sample_src = PROJECT_ROOT / "data/raw/NEU-DET/IMAGES/scratches_1.jpg"
    if sample_src.exists():
        import shutil
        shutil.copy(sample_src, in_dir / "sample_test.jpg")
    else:
        dummy = np.full((200, 200, 3), 150, dtype=np.uint8)
        dummy[40:160, 40:60] = 20
        cv2.imwrite(str(in_dir / "sample_test.jpg"), dummy)

    summary = process_batch(
        input_dir=in_dir,
        output_dir=out_dir,
        severity_model_type="multimodal",
        device_name="cpu"
    )

    assert summary["successful_images"] >= 1
    assert summary["severity_model_type"] == "multimodal"

    spec_dir = out_dir / "sample_test"
    assert spec_dir.exists()
    spec_json_path = spec_dir / "specimen_summary.json"
    assert spec_json_path.exists()

    with open(spec_json_path, "r", encoding="utf-8") as f:
        spec_data = json.load(f)

    assert spec_data["specimen_id"] == "sample_test"
    assert spec_data["processing_status"] == "SUCCESS"
    assert len(spec_data["defects"]) > 0
    d0 = spec_data["defects"][0]
    assert d0["severity_model_type"] == "multimodal"
    assert "neural_severity_mean" in d0
    assert "neural_severity_grade" in d0
    assert "conformal_interval_width" in d0
    assert "qc_status" in d0


def test_multimodal_standalone_vs_pipeline_equivalence():
    """Verifies exact numerical parity between standalone evaluation forward pass and production model."""
    ckpt_path = PROJECT_ROOT / "models/multimodal_severity_model.pt"
    scaler_path = PROJECT_ROOT / "models/multimodal_feature_scaler.json"
    features_csv = PROJECT_ROOT / "data/processed/defect_features.csv"
    test_txt = PROJECT_ROOT / "data/splits/test.txt"

    if not (ckpt_path.exists() and scaler_path.exists() and features_csv.exists() and test_txt.exists()):
        pytest.skip("Required model or data files missing for equivalence test.")

    df_raw = pd.read_csv(features_csv)
    with open(test_txt) as f:
        test_files = set(Path(line.strip()).name for line in f if line.strip())

    test_df = df_raw[df_raw["image_filename"].isin(test_files)].reset_index(drop=True)
    sample = test_df.iloc[0]
    img_name = sample["image_filename"]

    device = torch.device("cpu")
    model = MultimodalSeverityFusionModel(
        feature_dim=len(FEATURE_COLS_38),
        visual_dim=1280,
        visual_proj_dim=256,
        tabular_proj_dim=128,
        fusion_dim=128,
        num_classes=4,
        dropout_rate=0.3,
        pretrained=False
    ).to(device)
    model.load_state_dict(torch.load(str(ckpt_path), map_location=device))
    model.eval()

    scaler = FeatureStandardScaler.load(scaler_path)

    # Load and preprocess crop
    img_bgr = cv2.imread(str(PROJECT_ROOT / "data/raw/NEU-DET/IMAGES" / img_name))
    h, w = img_bgr.shape[:2]
    pad = 10
    x1 = max(0, int(round(sample["bbox_xmin"])) - pad)
    y1 = max(0, int(round(sample["bbox_ymin"])) - pad)
    x2 = min(w, int(round(sample["bbox_xmax"])) + pad)
    y2 = min(h, int(round(sample["bbox_ymax"])) + pad)
    crop = img_bgr[y1:y2, x1:x2] if (x2 - x1) >= 2 and (y2 - y1) >= 2 else img_bgr
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    crop_resized = cv2.resize(crop_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)

    from torchvision import transforms
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    tensor_crop = normalize(transforms.ToTensor()(crop_resized)).unsqueeze(0).to(device)

    # Scale tabular features
    scaled_tab = scaler.transform(pd.DataFrame([sample]))
    tensor_tab = torch.tensor(scaled_tab, dtype=torch.float32).to(device)

    # Standalone evaluation path (via embeddings)
    with torch.no_grad():
        feats = model.visual_backbone(tensor_crop)
        pooled = model.avgpool(feats)
        vis_emb = torch.flatten(pooled, 1)
        pred_eval, _ = model.forward_from_embeddings(vis_emb, tensor_tab, mode="fused", enable_mc_dropout=False)

    # Direct production forward pass
    with torch.no_grad():
        pred_prod, _ = model(tensor_crop, tensor_tab)

    diff = abs(pred_eval.item() - pred_prod.item())
    assert diff < 1e-5, f"Discrepancy {diff} exceeds tolerance 1e-5"


def test_backward_compatibility_efficientnet(tmp_path):
    """Verifies run_pipeline supports legacy 'efficientnet' mode."""
    models_eff = load_pipeline_models(
        detector_weights="models/detector_yolo.pt",
        severity_model_type="efficientnet",
        neural_severity_weights="models/severity_efficientnet_v2.pt",
        conformal_calibrator_path="models/conformal_calibrator.json",
        temperature_scaler_path="models/temperature_scaler.json",
        device_name="cpu"
    )
    sample_img = PROJECT_ROOT / "data/raw/NEU-DET/IMAGES/scratches_1.jpg"
    out_dir = tmp_path / "eff_test"
    records = process_single_image(
        image_path=sample_img,
        pipeline_models=models_eff,
        output_dir=out_dir
    )
    assert len(records) > 0
    assert records[0]["severity_model_type"] == "efficientnet"


def test_backward_compatibility_random_forest(tmp_path):
    """Verifies run_pipeline supports legacy 'random_forest' mode."""
    models_rf = load_pipeline_models(
        detector_weights="models/detector_yolo.pt",
        severity_model_type="random_forest",
        rf_model_path="models/severity_rf.pkl",
        device_name="cpu"
    )
    sample_img = PROJECT_ROOT / "data/raw/NEU-DET/IMAGES/scratches_1.jpg"
    out_dir = tmp_path / "rf_test"
    records = process_single_image(
        image_path=sample_img,
        pipeline_models=models_rf,
        output_dir=out_dir
    )
    assert len(records) > 0
    assert records[0]["severity_model_type"] == "random_forest"
