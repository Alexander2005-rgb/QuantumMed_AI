"""MRI Preprocessing Pipeline for Alzheimer's Disease Research (Phase 9).

Supports:
1. NIfTI (.nii / .nii.gz) loading and RAS canonical orientation via nibabel.
2. Skull-stripping integration (ANTs / FSL BET when installed, else explicit blocker).
3. Trilinear spatial resampling to target shape (default 64x64x64).
4. Robust percentile clipping + foreground z-score intensity normalization.
5. Strict participant-level train/val/test splitting (zero slice/session leakage).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import zoom
from sklearn.model_selection import GroupShuffleSplit


@dataclass
class PreprocessConfig:
    target_shape: Tuple[int, int, int] = (64, 64, 64)
    clip_percentiles: Tuple[float, float] = (0.5, 99.5)
    skull_strip_method: str = "auto"  # "ants", "fsl", "none", "auto"
    random_state: int = 42
    test_size: float = 0.2
    val_size: float = 0.15


def detect_skull_strip_tool() -> Optional[str]:
    """Detect whether ANTs or FSL BET is installed on PATH."""
    if shutil.which("antsBrainExtraction.sh"):
        return "ants"
    if shutil.which("bet"):
        return "fsl"
    return None


def load_nifti_ras(nifti_path: Path) -> np.ndarray:
    """Load a NIfTI volume and reorient to canonical RAS+ space."""
    try:
        import nibabel as nib
    except ImportError as exc:
        raise ImportError(
            "nibabel is required to load NIfTI (.nii/.nii.gz) volumes. "
            "Install with: pip install nibabel"
        ) from exc

    img = nib.load(str(nifti_path))
    canonical = nib.as_closest_canonical(img)
    data = canonical.get_fdata(dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"Expected 3D MRI volume, got shape {data.shape} for {nifti_path}")
    return data


def run_skull_stripping(
    input_nifti: Path,
    output_nifti: Path,
    method: str = "auto",
    template_path: Optional[Path] = None,
    prob_mask_path: Optional[Path] = None,
) -> Path:
    """Run anatomical skull stripping via ANTs or FSL BET."""
    resolved = detect_skull_strip_tool() if method == "auto" else method
    if resolved is None or resolved == "none":
        raise RuntimeError(
            "Skull stripping tool (ANTs antsBrainExtraction.sh or FSL bet) is not available. "
            "Documented blocker: install ANTs or FSL, or pass skull_strip_method='none' for pre-stripped volumes."
        )

    output_nifti.parent.mkdir(parents=True, exist_ok=True)
    if resolved == "fsl":
        subprocess.run(
            ["bet", str(input_nifti), str(output_nifti), "-f", "0.5", "-R"],
            check=True,
        )
        return output_nifti

    if resolved == "ants":
        if not template_path or not prob_mask_path:
            raise ValueError("ANTs skull stripping requires template_path and prob_mask_path.")
        prefix = str(output_nifti.with_suffix("")) + "_"
        subprocess.run(
            [
                "antsBrainExtraction.sh",
                "-d", "3",
                "-a", str(input_nifti),
                "-e", str(template_path),
                "-m", str(prob_mask_path),
                "-o", prefix,
            ],
            check=True,
        )
        return Path(f"{prefix}BrainExtractionBrain.nii.gz")

    raise ValueError(f"Unsupported skull-stripping method: {resolved}")


def resample_volume(volume: np.ndarray, target_shape: Tuple[int, int, int]) -> np.ndarray:
    """Resample a 3D MRI volume to target_shape using trilinear interpolation."""
    if volume.shape == target_shape:
        return volume.astype(np.float32, copy=False)
    factors = tuple(t / s for t, s in zip(target_shape, volume.shape))
    resampled = zoom(volume, zoom=factors, order=1)
    return resampled.astype(np.float32)


def normalize_intensity(
    volume: np.ndarray,
    clip_percentiles: Tuple[float, float] = (0.5, 99.5),
) -> np.ndarray:
    """Clip extreme intensities and z-score normalize foreground voxels."""
    low, high = np.percentile(volume, clip_percentiles)
    clipped = np.clip(volume, low, high)
    fg_mask = clipped > clipped.min()
    if not np.any(fg_mask):
        return np.zeros_like(clipped, dtype=np.float32)
    fg_vals = clipped[fg_mask]
    mean = float(np.mean(fg_vals))
    std = float(np.std(fg_vals))
    if std < 1e-6:
        return np.zeros_like(clipped, dtype=np.float32)
    normalized = np.zeros_like(clipped, dtype=np.float32)
    normalized[fg_mask] = (clipped[fg_mask] - mean) / std
    return normalized


def preprocess_volume_array(volume: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Resample and normalize an in-memory 3D MRI array."""
    resampled = resample_volume(volume, cfg.target_shape)
    return normalize_intensity(resampled, cfg.clip_percentiles)


def create_participant_splits(
    manifest_df: pd.DataFrame,
    participant_col: str = "participant_id",
    label_col: str = "label",
    test_size: float = 0.2,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Dict[str, List[int]]:
    """Split scan indices strictly by participant_id so no subject leaks across splits."""
    if participant_col not in manifest_df.columns or label_col not in manifest_df.columns:
        raise ValueError(f"Manifest must include '{participant_col}' and '{label_col}' columns.")

    indices = np.arange(len(manifest_df))
    groups = manifest_df[participant_col].astype(str).values
    y = manifest_df[label_col].values

    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(gss_test.split(indices, y, groups))

    rel_val = val_size / max(1e-6, (1.0 - test_size))
    gss_val = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=random_state + 1)
    tr_sub, val_sub = next(gss_val.split(train_val_idx, y[train_val_idx], groups[train_val_idx]))

    train_idx = train_val_idx[tr_sub]
    val_idx = train_val_idx[val_sub]

    # Verify zero participant overlap
    p_train = set(groups[train_idx])
    p_val = set(groups[val_idx])
    p_test = set(groups[test_idx])
    assert p_train.isdisjoint(p_val) and p_train.isdisjoint(p_test) and p_val.isdisjoint(p_test), (
        "Participant leakage detected across splits!"
    )

    return {
        "train": train_idx.tolist(),
        "val": val_idx.tolist(),
        "test": test_idx.tolist(),
    }


def run_preprocessing_pipeline(
    raw_dir: Path,
    processed_dir: Path,
    metadata_dir: Path,
    cfg: Optional[PreprocessConfig] = None,
) -> Dict[str, object]:
    """Execute end-to-end MRI preprocessing when participants.csv and NIfTI scans exist."""
    cfg = cfg or PreprocessConfig()
    manifest_path = raw_dir / "participants.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"MRI manifest not found at {manifest_path}. "
            "See backend/research/alzheimers_mri/dataset_investigation.md for ADNI/OASIS access instructions."
        )

    df = pd.read_csv(manifest_path)
    splits = create_participant_splits(
        df, test_size=cfg.test_size, val_size=cfg.val_size, random_state=cfg.random_state
    )

    vol_dir = processed_dir / "volumes"
    vol_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    processed_records = []
    for idx, row in df.iterrows():
        scan_path = raw_dir / str(row["scan_path"])
        vol = load_nifti_ras(scan_path)
        proc = preprocess_volume_array(vol, cfg)
        out_file = vol_dir / f"scan_{idx:05d}.npy"
        np.save(out_file, proc)
        processed_records.append({
            "index": int(idx),
            "participant_id": str(row["participant_id"]),
            "label": int(row["label"]),
            "volume_path": str(out_file),
        })

    (processed_dir / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    audit = {
        "config": asdict(cfg),
        "total_scans": len(processed_records),
        "unique_participants": int(df["participant_id"].nunique()),
        "skull_strip_tool_detected": detect_skull_strip_tool(),
        "split_counts": {k: len(v) for k, v in splits.items()},
    }
    (metadata_dir / "preprocessing_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    return audit
