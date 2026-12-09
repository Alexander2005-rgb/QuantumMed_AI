"""Classical 3D CNN for Volumetric Alzheimer's MRI Classification (Phase 9)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset


class Conv3DBackbone(nn.Module):
    """Compact 3D convolutional feature extractor for T1-weighted MRI volumes."""

    def __init__(self, in_channels: int = 1, latent_dim: int = 64):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv3d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((1, 1, 1)),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(64, latent_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.proj(x)


class ClassicalMRI3DCNN(nn.Module):
    """End-to-end 3D CNN binary classifier returning raw logits."""

    def __init__(self, in_channels: int = 1, latent_dim: int = 64):
        super().__init__()
        self.backbone = Conv3DBackbone(in_channels=in_channels, latent_dim=latent_dim)
        self.classifier = nn.Linear(latent_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.classifier(feats).squeeze(-1)


@dataclass
class TrainConfig:
    epochs: int = 25
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 5
    seed: int = 42


def train_mri_classifier(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    checkpoint_path: Path,
    cfg: Optional[TrainConfig] = None,
) -> Dict[str, float]:
    """Train a PyTorch 3D MRI classifier with early stopping on validation loss."""
    cfg = cfg or TrainConfig()
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).float()),
        batch_size=cfg.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val).float(), torch.from_numpy(y_val).float()),
        batch_size=cfg.batch_size,
        shuffle=False,
    )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_val_loss = float("inf")
    best_metrics: Dict[str, float] = {}
    epochs_no_improve = 0
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        val_losses = []
        val_probs, val_targets = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                val_losses.append(float(criterion(logits, yb).item()))
                val_probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
                val_targets.extend(yb.cpu().numpy().tolist())

        mean_val_loss = float(np.mean(val_losses))
        preds = [1 if p >= 0.5 else 0 for p in val_probs]
        val_acc = float(accuracy_score(val_targets, preds))
        val_auc = (
            float(roc_auc_score(val_targets, val_probs))
            if len(set(val_targets)) > 1
            else float("nan")
        )

        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            best_metrics = {
                "best_epoch": epoch,
                "best_val_loss": mean_val_loss,
                "best_val_accuracy": val_acc,
                "best_val_roc_auc": val_auc,
            }
            torch.save(model.state_dict(), checkpoint_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                break

    return best_metrics
