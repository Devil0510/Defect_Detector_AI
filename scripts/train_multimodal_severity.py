#!/usr/bin/env python3
"""
Train Multimodal Defect Severity Fusion Model.

Trains a dual-branch neural network combining EfficientNet-V2 visual embeddings
with normalized 38-dimensional handcrafted features against current defect-specific targets.

Guarantees:
- Zero data leakage (StandardScaler fitted strictly on training partition).
- Consistent defect-weighted target ground truth.
- Saves model checkpoint, scaler parameters, and architecture configuration.
"""

import os
import sys
import json
import argparse
import time
from pathlib import Path
from typing import Dict, Any, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

# Add root directory to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import get_logger
from src.severity.index_calculator import TransparentSeverityIndexCalculator
from src.severity.multimodal_fusion import (
    MultimodalSeverityFusionModel,
    FeatureStandardScaler,
    FEATURE_COLS_38,
    prepare_38d_feature_dataframe
)

logger = get_logger("train_multimodal_severity")

def extract_visual_embeddings_batched(
    df: pd.DataFrame,
    images_dir: Path,
    backbone: nn.Module,
    device: torch.device,
    batch_size: int = 32,
    pad: int = 10
) -> torch.Tensor:
    """
    Extracts 1280-D visual embeddings from EfficientNet-V2 in vectorized batches.
    Caches loaded images in memory to minimize disk I/O.
    """
    backbone.eval()
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    to_tensor = transforms.ToTensor()

    img_cache: Dict[str, np.ndarray] = {}
    unique_images = df["image_filename"].unique()
    logger.info(f"Loading {len(unique_images)} images into RAM for fast embedding extraction...")
    for img_name in unique_images:
        p = images_dir / img_name
        im = cv2.imread(str(p))
        img_cache[img_name] = cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im is not None else np.zeros((200, 200, 3), dtype=np.uint8)

    embeddings = []
    logger.info(f"Extracting visual embeddings across {len(df)} defect crops...")

    with torch.no_grad():
        for start_idx in range(0, len(df), batch_size):
            end_idx = min(start_idx + batch_size, len(df))
            batch_crops = []

            for i in range(start_idx, end_idx):
                row = df.iloc[i]
                image = img_cache[row["image_filename"]]
                h, w = image.shape[:2]

                x1 = max(0, int(round(row["bbox_xmin"])) - pad)
                y1 = max(0, int(round(row["bbox_ymin"])) - pad)
                x2 = min(w, int(round(row["bbox_xmax"])) + pad)
                y2 = min(h, int(round(row["bbox_ymax"])) + pad)

                crop = image[y1:y2, x1:x2] if (x2 - x1) >= 2 and (y2 - y1) >= 2 else image
                crop_resized = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)
                t_crop = normalize(to_tensor(crop_resized))
                batch_crops.append(t_crop.unsqueeze(0))

            batch_tensor = torch.cat(batch_crops, dim=0).to(device)
            feat_map = backbone.visual_backbone(batch_tensor)
            pooled = backbone.avgpool(feat_map)
            flat = torch.flatten(pooled, 1).cpu()
            embeddings.append(flat)

    return torch.cat(embeddings, dim=0)

def train_multimodal_model(
    features_csv: str | Path,
    splits_dir: str | Path,
    images_dir: str | Path,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    output_model: str | Path = "models/multimodal_severity_model.pt",
    output_scaler: str | Path = "models/multimodal_feature_scaler.json",
    output_config: str | Path = "models/multimodal_config.json"
):
    df_raw = pd.read_csv(features_csv)
    splits_path = Path(splits_dir)
    img_path = Path(images_dir)

    train_files = set(Path(f).name for f in open(splits_path / "train.txt").read().splitlines() if f.strip())
    val_files = set(Path(f).name for f in open(splits_path / "val.txt").read().splitlines() if f.strip())

    # 1. Compute ground truth using the current defect-specific weighted targets
    calc = TransparentSeverityIndexCalculator()
    scores, cat_ids = [], []
    for _, row in df_raw.iterrows():
        s = calc.compute_severity_score(row)
        _, cid = calc.get_severity_category(s)
        scores.append(s)
        cat_ids.append(cid)

    df_raw["severity_score"] = scores
    df_raw["severity_id"] = cat_ids

    train_df = df_raw[df_raw["image_filename"].isin(train_files)].reset_index(drop=True)
    val_df = df_raw[df_raw["image_filename"].isin(val_files)].reset_index(drop=True)

    logger.info(f"Dataset partitioned: Train={len(train_df)}, Val={len(val_df)}")

    # 2. Fit FeatureStandardScaler exclusively on training split (ZERO LEAKAGE)
    scaler = FeatureStandardScaler(feature_names=FEATURE_COLS_38)
    scaler.fit(train_df)
    scaler.save(output_scaler)
    logger.info(f"Fitted 38-D feature scaler on train partition and saved to {output_scaler}")

    X_train_tab = scaler.transform(train_df)
    X_val_tab = scaler.transform(val_df)

    # 3. Initialize Model & Extract Visual Embeddings
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Initializing MultimodalSeverityFusionModel on device: {device}")

    model = MultimodalSeverityFusionModel(
        feature_dim=len(FEATURE_COLS_38),
        visual_dim=1280,
        visual_proj_dim=256,
        tabular_proj_dim=128,
        fusion_dim=128,
        num_classes=4,
        dropout_rate=0.3,
        pretrained=True
    ).to(device)

    # Extract visual embeddings
    logger.info("Extracting visual embeddings for train partition...")
    X_train_vis = extract_visual_embeddings_batched(train_df, img_path, model, device, batch_size=batch_size)
    logger.info("Extracting visual embeddings for validation partition...")
    X_val_vis = extract_visual_embeddings_batched(val_df, img_path, model, device, batch_size=batch_size)

    # Convert to PyTorch Tensors
    y_train_s = torch.tensor(train_df["severity_score"].values, dtype=torch.float32)
    y_train_c = torch.tensor(train_df["severity_id"].values, dtype=torch.long)
    y_val_s = torch.tensor(val_df["severity_score"].values, dtype=torch.float32)
    y_val_c = torch.tensor(val_df["severity_id"].values, dtype=torch.long)

    train_dataset = TensorDataset(X_train_vis, torch.tensor(X_train_tab, dtype=torch.float32), y_train_s, y_train_c)
    val_dataset = TensorDataset(X_val_vis, torch.tensor(X_val_tab, dtype=torch.float32), y_val_s, y_val_c)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Trainable parameters (Visual Projection + Tabular Projection + Fusion MLP + Heads)
    trainable_params = (
        list(model.visual_proj.parameters()) +
        list(model.tabular_proj.parameters()) +
        list(model.fusion_mlp.parameters()) +
        list(model.regression_head.parameters()) +
        list(model.classification_head.parameters())
    )

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    criterion_reg = nn.SmoothL1Loss()
    criterion_cls = nn.CrossEntropyLoss()

    best_val_mae = float("inf")
    best_state = None

    logger.info(f"Starting multimodal fusion training for {epochs} epochs...")
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        for v_emb, t_feat, score_t, cat_t in train_loader:
            v_emb, t_feat = v_emb.to(device), t_feat.to(device)
            score_t, cat_t = score_t.to(device), cat_t.to(device)

            optimizer.zero_grad()
            pred_score, pred_logits = model.forward_from_embeddings(v_emb, t_feat, mode="fused", enable_mc_dropout=False)

            loss_r = criterion_reg(pred_score, score_t)
            loss_c = criterion_cls(pred_logits, cat_t)
            loss = loss_r + 0.5 * loss_c

            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(v_emb)

        train_loss /= len(train_dataset)
        scheduler.step()

        # Validation
        model.eval()
        val_mae = 0.0
        val_correct = 0

        with torch.no_grad():
            for v_emb, t_feat, score_t, cat_t in val_loader:
                v_emb, t_feat = v_emb.to(device), t_feat.to(device)
                score_t, cat_t = score_t.to(device), cat_t.to(device)

                pred_score, pred_logits = model.forward_from_embeddings(v_emb, t_feat, mode="fused", enable_mc_dropout=False)
                val_mae += torch.sum(torch.abs(pred_score - score_t)).item()
                val_correct += (torch.argmax(pred_logits, dim=-1) == cat_t).sum().item()

        val_mae /= len(val_dataset)
        val_acc = val_correct / len(val_dataset)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state = model.state_dict().copy()

        if epoch % 5 == 0 or epoch == epochs or epoch == 1:
            logger.info(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Val MAE: {val_mae:.2f} pts | Val Acc: {val_acc*100:.1f}%")

    total_time = time.time() - t0
    logger.info(f"Training completed in {total_time:.1f}s. Best Val MAE: {best_val_mae:.2f} points.")

    # Save best checkpoint
    out_model_p = Path(output_model)
    out_model_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, str(out_model_p))
    logger.info(f"Saved best multimodal model weights to: {out_model_p}")

    # Save config
    config_data = {
        "architecture": "MultimodalSeverityFusionModel",
        "visual_backbone": "EfficientNet-V2-S",
        "feature_dim": len(FEATURE_COLS_38),
        "feature_cols": FEATURE_COLS_38,
        "visual_dim": 1280,
        "visual_proj_dim": 256,
        "tabular_proj_dim": 128,
        "fusion_dim": 128,
        "num_classes": 4,
        "best_val_mae_points": best_val_mae,
        "training_epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "device_used": str(device),
        "target_weighting": "DEFAULT_DEFECT_WEIGHTS (Defect-Specific)"
    }
    with open(output_config, "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=4)
    logger.info(f"Saved model configuration to: {output_config}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Multimodal Defect Severity Fusion Model.")
    parser.add_argument("--features_csv", type=str, default="data/processed/defect_features.csv")
    parser.add_argument("--splits_dir", type=str, default="data/splits")
    parser.add_argument("--images_dir", type=str, default="data/raw/NEU-DET/IMAGES")
    parser.add_argument("--epochs", type=int, default=25, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--output_model", type=str, default="models/multimodal_severity_model.pt")
    parser.add_argument("--output_scaler", type=str, default="models/multimodal_feature_scaler.json")
    parser.add_argument("--output_config", type=str, default="models/multimodal_config.json")
    args = parser.parse_args()

    train_multimodal_model(
        features_csv=args.features_csv,
        splits_dir=args.splits_dir,
        images_dir=args.images_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        output_model=args.output_model,
        output_scaler=args.output_scaler,
        output_config=args.output_config
    )
