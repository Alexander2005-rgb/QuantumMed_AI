# QuantumMed AI — Alzheimer’s final evaluation

Synthetic dataset; research only. Neural model families selected using validation only. Classical baselines are reported on validation only. No clinical diagnosis or quantum advantage established.

## full_assessment
Frozen hybrid, seed 11, threshold 0.5. Best classical validation baseline: xgboost, AUC 0.9429.
| Metric | Validation | Test | 95% bootstrap interval |
|---|---:|---:|---:|
| accuracy | 0.8478 | 0.8173 | 0.7740 to 0.8576 |
| balanced_accuracy | 0.8307 | 0.8110 | 0.7624 to 0.8557 |
| precision | 0.7928 | 0.7200 | 0.6575 to 0.7851 |
| sensitivity | 0.7719 | 0.7895 | 0.7105 to 0.8596 |
| specificity | 0.8894 | 0.8325 | 0.7799 to 0.8804 |
| f1_score | 0.7822 | 0.7531 | 0.6926 to 0.8083 |
| roc_auc | 0.8993 | 0.9039 | 0.8666 to 0.9368 |
| average_precision | 0.8628 | 0.8179 | 0.7487 to 0.8933 |
| mcc | 0.6654 | 0.6103 | 0.5159 to 0.6977 |
| brier_score | 0.1124 | 0.1274 | 0.1010 to 0.1556 |
![Calibration](full_assessment/figures/calibration_curve.png)
![ROC](full_assessment/figures/roc_curve.png)
## reduced_screening
Frozen classical_dnn, seed 33, threshold 0.5. Best classical validation baseline: logistic_regression, AUC 0.5001.
| Metric | Validation | Test | 95% bootstrap interval |
|---|---:|---:|---:|
| accuracy | 0.6460 | 0.6471 | 0.6471 to 0.6471 |
| balanced_accuracy | 0.5000 | 0.5000 | 0.5000 to 0.5000 |
| precision | 0.0000 | 0.0000 | 0.0000 to 0.0000 |
| sensitivity | 0.0000 | 0.0000 | 0.0000 to 0.0000 |
| specificity | 1.0000 | 1.0000 | 1.0000 to 1.0000 |
| f1_score | 0.0000 | 0.0000 | 0.0000 to 0.0000 |
| roc_auc | 0.4922 | 0.4787 | 0.4139 to 0.5457 |
| average_precision | 0.3988 | 0.3855 | 0.3298 to 0.4565 |
| mcc | 0.0000 | 0.0000 | 0.0000 to 0.0000 |
| brier_score | 0.2283 | 0.2288 | 0.2268 to 0.2308 |
![Calibration](reduced_screening/figures/calibration_curve.png)
![ROC](reduced_screening/figures/roc_curve.png)
## Limitations
Percentile intervals from 2,000 paired, class-stratified resamples are conditional on frozen models, observed class counts and this synthetic cohort. No retraining, external validation, calibration fitting or threshold tuning. The full model may rely on diagnosis-related variables. Paired differences are descriptive, not causal. No future-onset prediction.
## Reproducibility
Bundle SHA-256: 1aca441346be49d4b4723030e10a9a0b4b32640eeb997dc15da5856e32b1453a. Bootstrap seed: 2026.