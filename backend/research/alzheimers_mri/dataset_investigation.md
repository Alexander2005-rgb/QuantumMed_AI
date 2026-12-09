# Alzheimer's MRI Dataset Investigation & Access Status

## 1. Objective
Evaluate real-world structural T1-weighted MRI cohorts (ADNI and OASIS) for training and benchmarking volumetric 3D Classical CNN, Hybrid Quantum-Classical MRI, and Multimodal Fusion models for Alzheimer's Disease research.

## 2. Candidate Public Research Cohorts

### 2.1 ADNI (Alzheimer's Disease Neuroimaging Initiative)
- **Portal:** https://adni.loni.usc.edu/
- **Modalities:** T1-weighted 3D MP-RAGE structural MRI (NIfTI / DICOM), longitudinal cognitive scores (MMSE, CDR, ADAS-Cog), CSF/plasma biomarkers, demographics.
- **Access Requirements:**
  - Formal online data-use application via the LONI Image & Data Archive (IDA).
  - Signed ADNI Data Use Agreement (DUA) and institutional/researcher verification.
  - Approval by the ADNI Data and Publications Committee (DPC).
- **Redistribution:** Strictly prohibited; raw/processed scans must not be redistributed or bundled in public repositories.

### 2.2 OASIS (Open Access Series of Imaging Studies)
- **Portal:** https://www.oasis-brains.org/
- **Cohorts:**
  - **OASIS-1 / OASIS-2:** Cross-sectional and longitudinal T1-weighted MRI with CDR clinical ratings.
  - **OASIS-3:** Longitudinal neuroimaging, clinical, cognitive, and biomarker dataset (1,000+ participants).
- **Access Requirements:**
  - Requires registration and acceptance of the OASIS Data Use Agreement (DUA) via XNAT Central / NITRC.
  - Credentials / authenticated download session required.

## 3. Current Environment Blocker
- **Status:** **BLOCKED — Dataset Credentials & Raw MRI Data Unavailable**
- Neither ADNI nor OASIS credentials/DUA tokens are configured in this workspace, and `datasets/raw/alzheimers_mri/` currently contains no NIfTI (`.nii` / `.nii.gz`) volumes.
- Per project governance and research integrity rules:
  1. Access controls and DUA gates are **not** bypassed.
  2. No synthetic MRI metrics, fabricated ROC-AUC scores, or unverified clinical claims are generated.
  3. All Phase 9 MRI preprocessing, model architectures, Grad-CAM, and participant-level benchmarking code are implemented and unit-tested against structural tensor shapes, ready to execute once an authorized researcher places NIfTI volumes and participant manifests into `datasets/raw/alzheimers_mri/`.

## 4. Expected Local Directory Layout (Once Authorized)
```text
datasets/
  raw/alzheimers_mri/
    participants.csv          # columns: participant_id, session_id, scan_path, label (0=CN, 1=AD)
    sub-0001/anat/*.nii.gz
  processed/alzheimers_mri/
    volumes/                  # resampled 64x64x64 or 96x96x96 float32 .npy volumes
    splits.json               # participant-level train/val/test assignments
  metadata/alzheimers_mri/
    preprocessing_audit.json
```

## 5. Optional System Dependencies for Skull Stripping
- `nibabel` (`pip install nibabel`) for reading `.nii` / `.nii.gz` NIfTI volumes.
- **ANTs** (`antsBrainExtraction.sh`) or **FSL** (`bet`) for anatomical skull stripping. When absent, `preprocess_mri.py` documents the skull-stripping blocker and supports intensity-percentile brain-region masking only as an explicit fallback flag.
