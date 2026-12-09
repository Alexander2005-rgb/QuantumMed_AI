"""Multimodal MRI + Clinical Tabular Fusion Model for Alzheimer's Research (Phase 9).

Enforces strict participant-ID alignment so fusion only runs when the same
verified participant has both MRI and clinical tabular records.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd
import torch
import torch.nn as nn

from backend.research.alzheimers_mri.classical_cnn import Conv3DBackbone
from backend.research.alzheimers_mri.hybrid_mri_model import build_quantum_layer


def align_multimodal_participants(
    mri_manifest: pd.DataFrame,
    clinical_df: pd.DataFrame,
    participant_col: str = "participant_id",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Inner-join MRI and clinical tables strictly on verified participant_id."""
    if participant_col not in mri_manifest.columns or participant_col not in clinical_df.columns:
        raise ValueError(f"Both tables must contain '{participant_col}' for verified fusion.")

    common_ids = sorted(
        set(mri_manifest[participant_col].astype(str))
        & set(clinical_df[participant_col].astype(str))
    )
    if not common_ids:
        raise ValueError("No overlapping verified participant_id records between MRI and clinical data.")

    mri_aligned = (
        mri_manifest[mri_manifest[participant_col].astype(str).isin(common_ids)]
        .drop_duplicates(subset=[participant_col])
        .sort_values(participant_col)
        .reset_index(drop=True)
    )
    clin_aligned = (
        clinical_df[clinical_df[participant_col].astype(str).isin(common_ids)]
        .drop_duplicates(subset=[participant_col])
        .sort_values(participant_col)
        .reset_index(drop=True)
    )
    return mri_aligned, clin_aligned


class MultimodalAlzheimersFusion(nn.Module):
    """Fuses 3D MRI volumetric embeddings with clinical tabular embeddings."""

    def __init__(
        self,
        clinical_input_dim: int,
        use_quantum_head: bool = True,
        n_qubits: int = 4,
        n_layers: int = 2,
    ):
        super().__init__()
        self.use_quantum_head = use_quantum_head
        self.mri_branch = Conv3DBackbone(in_channels=1, latent_dim=32)
        self.clinical_branch = nn.Sequential(
            nn.Linear(clinical_input_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(inplace=True),
        )
        fused_dim = 32 + 16
        if use_quantum_head:
            self.fusion_proj = nn.Linear(fused_dim, n_qubits)
            self.quantum_head = build_quantum_layer(n_qubits=n_qubits, n_layers=n_layers)
            self.readout = nn.Linear(n_qubits, 1)
        else:
            self.classical_head = nn.Sequential(
                nn.Linear(fused_dim, 16),
                nn.ReLU(inplace=True),
                nn.Linear(16, 1),
            )

    def forward(self, volume: torch.Tensor, clinical: torch.Tensor) -> torch.Tensor:
        z_img = self.mri_branch(volume)
        z_clin = self.clinical_branch(clinical)
        fused = torch.cat([z_img, z_clin], dim=-1)
        if self.use_quantum_head:
            angles = torch.tanh(self.fusion_proj(fused)) * torch.pi
            q_out = self.quantum_head(angles)
            return self.readout(q_out).squeeze(-1)
        return self.classical_head(fused).squeeze(-1)
