# QuantumMed AI
## Cardiovascular Disease Prediction
### Final Research Evaluation

## 1. Research objective
Investigate the predictive performance of classical and hybrid quantum-classical neural networks for cardiovascular disease classification.

## 2. Experimental methodology
The dataset was divided into stratified training, validation and test partitions. Preprocessing was fitted on training data. Both neural-network architectures were trained using five paired random seeds under matched CPU and optimisation settings.

## 3. Validation benchmark

| Model | Mean ROC-AUC | SD | Mean sensitivity |
|---|---:|---:|---:|
| hybrid | 0.8010 | 0.0007 | 0.6767 |
| dnn | 0.8010 | 0.0003 | 0.6845 |

## 4. Final model selection

- Selected model: Hybrid Quantum-Classical Neural Network
- Random seed: 22
- Best epoch: 26
- Parameters: 517
- Quantum parameters: 24
- Classification threshold: 0.5
- Selection criterion: mean validation ROC-AUC with predefined tie breakers.

## 5. Final test results

- Test samples: 10287
- Positive samples: 5090
- Negative samples: 5197
- Bootstrap resamples: 2000

| Metric | Test score | 95% CI |
|---|---:|---:|
| accuracy | 0.7353 | [0.7268, 0.7432] |
| precision | 0.7567 | [0.7466, 0.7662] |
| sensitivity | 0.6855 | [0.6723, 0.6978] |
| specificity | 0.7841 | [0.7728, 0.7945] |
| f1_score | 0.7193 | [0.7099, 0.7284] |
| roc_auc | 0.7976 | [0.7891, 0.8058] |
| average_precision | 0.7769 | [0.7653, 0.7885] |
| mcc | 0.4721 | [0.4551, 0.4878] |
| brier_score | 0.1823 | [0.1785, 0.1863] |

## 6. Confusion matrix

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 4075 | 1122 |
| Positive | 1601 | 3489 |

![Confusion matrix](figures/confusion_matrix.png)

## 7. Discrimination performance
The selected model achieved a test ROC-AUC of 0.7976, with a 95% stratified bootstrap interval of 0.7891 to 0.8058.

![ROC curve](figures/roc_curve.png)

![PR curve](figures/precision_recall_curve.png)

## 8. Probability performance
The test Brier score was 0.1823. This measures squared prediction error for the binary outcome.

![Calibration](figures/calibration_curve.png)

## 9. Limitations

- Quantum circuits were simulated on classical hardware.
- Only five training seeds were evaluated.
- Model selection was restricted to DNN and hybrid families.
- Bootstrap intervals are conditional on the frozen model.
- Stratified resampling fixes observed class proportions.
- No independent external validation was conducted.
- Dataset cleaning may affect the study population.
- The target represents recorded disease status, not future events.
- No clinical validity or quantum advantage has been established.

## 10. Conclusion
The Hybrid Quantum-Classical Neural Network was selected using validation-based benchmarking and evaluated on a reserved test partition. The reported metrics describe performance on this dataset under the specified experimental conditions. Further external validation is required.

## 11. Reproducibility
- Checkpoint SHA-256: 7e6848e41585b6e7787b83d5cba5e2414b5d445a65b700bbbb7f22fccd781856
- Test dataset SHA-256: 2abc75a34095446afbfea99b262cc3fcdbc38d3e910d3f21792b4f76a92d32ce
- Bootstrap seed: 2026

**Research and educational use only.**