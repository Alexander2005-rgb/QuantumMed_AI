# Alzheimer’s repeated benchmarking

Mode: full. Validation only; synthetic data; no test evaluation.

Five matched seeds per feature configuration. Intervals are unbounded Student t intervals across seeds on fixed data; not patient-population confidence intervals.

Two-sided paired t-tests for ROC-AUC are exploratory; Holm adjustment across the two configurations. Constant paired differences have no estimable t-test. Other metrics are descriptive.

Training time includes epoch validation and best-checkpoint writes, excludes model creation and final reporting. Inference is median of five warm batch passes on encoded validation data; excludes preprocessing.

No clinical validity or physical quantum advantage can be inferred.



    configuration  metric  paired_runs  dnn_mean  hybrid_mean  mean_difference_hybrid_minus_dnn  difference_std  ci95_lower  ci95_upper  t_statistic_exploratory  p_value_exploratory inference_status interpretation  holm_adjusted_p_value
  full_assessment roc_auc            5  0.888605     0.899047                          0.010442        0.007268    0.001418    0.019466                 3.212698             0.032505      exploratory  hybrid higher               0.065011
reduced_screening roc_auc            5  0.495053     0.482465                         -0.012589        0.024410   -0.042898    0.017720                -1.153169             0.313060      exploratory   hybrid lower               0.313060