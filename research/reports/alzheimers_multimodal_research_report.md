# QuantumMed AI — Alzheimer's Disease & Multimodal MRI Research Report

> **Research Disclaimer:** All models, evaluations, and explainability outputs in this report are strictly for academic research and benchmarking. None of the models are clinically validated or approved for medical diagnosis.

---

## 1. Executive Summary
This report documents the completed **tabular Alzheimer's Disease pipeline** (Phases 1–8) across two independent feature configurations (`full_assessment` and `reduced_screening`) and the **multimodal volumetric MRI pipeline architecture** (Phase 9).

- **Full Assessment (`full_assessment`, 32 raw → 38 encoded features):** Selected model from 5-seed benchmarking is **Hybrid QNN** (seed 11, 2,021 total parameters, 24 quantum parameters). On the held-out test set ($n = 323$, 114 positive / 209 negative), it achieved **ROC-AUC = 0.9039**, **Accuracy = 81.73%**, **Sensitivity = 78.95%**, and **Specificity = 83.25%**.
- **Reduced Screening (`reduced_screening`, 22 raw → 28 encoded features):** Selected model is **Classical DNN** (seed 33, 1,697 parameters, 0 quantum parameters). Excluding cognitive, functional, and symptom features reduced held-out performance to **ROC-AUC = 0.4787** and **Accuracy = 64.71%** (predicting all-negative: sensitivity = 0.00%, specificity = 100.00%). Consequently, `reduced_screening` is explicitly flagged as **not a clinically meaningful predictor**.
- **Phase 9 Multimodal MRI Pipeline:** Complete PyTorch + PennyLane volumetric 3D CNN, Hybrid Quantum 3D MRI, Multimodal Fusion, 3D Grad-CAM, and 2,000-resample bootstrap benchmarking modules are implemented. Training on real-world ADNI/OASIS NIfTI scans is currently **blocked** pending authorized Data Use Agreement (DUA) credentials.

---

## 2. Tabular Cohort & Dual-Configuration Design

| Configuration | Raw Features | Encoded Features | Included Domains |
|---|---:|---:|---|
| `full_assessment` | 32 | 38 | Demographics, lifestyle, medical history, blood pressure, lipid panel, MMSE, FunctionalAssessment, ADL, behavioural symptoms |
| `reduced_screening` | 22 | 28 | Demographics, lifestyle, medical history, blood pressure, lipid panel (excludes cognitive, functional, and symptom features) |

---

## 3. Held-Out Test Evaluation (Frozen Checkpoints)

All metrics below are directly observed from `research/results/alzheimers/final_evaluation/{config}/test_metrics.json` ($n = 323$ test samples, threshold = `0.5`):

| Metric | `full_assessment` (Hybrid QNN, seed 11) | `reduced_screening` (Classical DNN, seed 33) |
|---|---:|---:|
| **Accuracy** | 0.8173 (81.73%) | 0.6471 (64.71%) |
| **Balanced Accuracy** | 0.8110 | 0.5000 |
| **ROC-AUC** | 0.9039 | 0.4787 |
| **Average Precision** | 0.8179 | 0.3855 |
| **Sensitivity (Recall)** | 0.7895 | 0.0000 |
| **Specificity** | 0.8325 | 1.0000 |
| **Precision** | 0.7200 | 0.0000 |
| **F1 Score** | 0.7531 | 0.0000 |
| **MCC** | 0.6103 | 0.0000 |
| **Brier Score** | 0.1274 | 0.2288 |
| **Confusion Matrix (TN/FP/FN/TP)** | 174 / 35 / 24 / 90 | 209 / 0 / 114 / 0 |
| **Total / Quantum Params** | 2,021 / 24 | 1,697 / 0 |
| **Checkpoint SHA-256 (prefix)** | `976cdc2a8a15` | `99b27e301b64` |

### Key Scientific Finding
Removing cognitive (`MMSE`), functional (`FunctionalAssessment`, `ADL`), and behavioural symptom features causes ROC-AUC to drop from **0.9039** to **0.4787** (near-random discrimination). This confirms that tabular demographic, lifestyle, and cardiovascular risk factors alone do not separate classes in this cohort without cognitive/functional assessments.

---

## 4. SHAP Explainability Analysis

Global feature importance was computed using `shap.PermutationExplainer` with 16 training background samples and 32 validation records (`exploratory_only: true`), with local additivity verified within $\le 0.0001$.

### 4.1 Top 5 Features — `full_assessment` (Hybrid QNN)
1. **Activities of daily living (`ADL`)**: `mean |SHAP| = 0.1430` (18.58%)
2. **Behavioral Problems (`BehavioralProblems`)**: `mean |SHAP| = 0.1249` (16.24%)
3. **Functional Assessment (`FunctionalAssessment`)**: `mean |SHAP| = 0.0915` (11.89%)
4. **Memory Complaints (`MemoryComplaints`)**: `mean |SHAP| = 0.0887` (11.53%)
5. **MMSE score (`MMSE`)**: `mean |SHAP| = 0.0595` (7.73%)

### 4.2 Top 5 Features — `reduced_screening` (Classical DNN)
1. **Sleep Quality (`SleepQuality`)**: `mean |SHAP| = 0.0076` (15.62%)
2. **Systolic BP (`SystolicBP`)**: `mean |SHAP| = 0.0065` (13.50%)
3. **Cholesterol Triglycerides (`CholesterolTriglycerides`)**: `mean |SHAP| = 0.0045` (9.38%)
4. **HDL cholesterol (`CholesterolHDL`)**: `mean |SHAP| = 0.0034` (7.12%)
5. **Diastolic BP (`DiastolicBP`)**: `mean |SHAP| = 0.0026` (5.45%)

Note the 20× smaller magnitude of SHAP values in `reduced_screening` compared to `full_assessment`, consistent with its near-constant negative predictions.

---

## 5. Phase 9: Multimodal Volumetric MRI Pipeline Architecture

The following modules are implemented under `backend/research/alzheimers_mri/`:

1. **`preprocess_mri.py`**: Canonical RAS+ reorientation (`nibabel`), skull-stripping hooks (`ANTs` / `FSL BET`), trilinear resampling (`scipy.ndimage.zoom`), percentile clipping + foreground z-score normalization, and strict participant-level splitting via `GroupShuffleSplit` (zero subject/slice leakage).
2. **`classical_cnn.py`**: `Conv3DBackbone` + `ClassicalMRI3DCNN` with `BCEWithLogitsLoss`, AdamW, and early stopping.
3. **`hybrid_mri_model.py`**: `HybridQuantumMRI3DCNN` projecting 3D CNN latent representations to 4 qubits (`AngleEmbedding` + `StronglyEntanglingLayers`, PennyLane `default.qubit`).
4. **`multimodal_fusion.py`**: `MultimodalAlzheimersFusion` combining 3D MRI and clinical tabular branches with `align_multimodal_participants()` enforcing strict participant-ID inner join.
5. **`gradcam.py`**: `GradCAM3D` computing trilinear-upsampled volumetric activation maps for spatial interpretability.
6. **`benchmark_mri.py`**: `evaluate_mri_predictions()` computing 2,000-resample percentile bootstrap 95% confidence intervals.

### Dataset Access Blocker
- **Status:** **BLOCKED** — ADNI and OASIS-3 require formal DUA approval and authenticated credentials. No raw NIfTI volumes are present in `datasets/raw/alzheimers_mri/`. Access controls were not bypassed, and no MRI performance metrics have been fabricated.

---

## 6. Software & API Integration Summary
- **FastAPI ML Service:** `/api/alzheimers/*` (prediction, configurations, feature schemas, model registry, metrics, benchmarking) and `/api/alzheimers/explainability/*` (local & global SHAP with `Semaphore(4)` concurrency gate and optional 64-entry / 300s TTL LRU cache).
- **Node.js Express Gateway:** Proxies `/api/alzheimers/*` to FastAPI with optional consent-based MongoDB prediction persistence; `/api/history` and `/api/predictions/history` support disease/date filtering and full user history deletion.
- **React Frontend:** `AlzheimersPredictStudio.jsx`, `AlzheimersExplainabilityStudio.jsx`, `Dashboard.jsx`, `History.jsx`, `App.jsx`, and `Navbar.jsx`.
