# QuantumMed AI - Alzheimer's Dataset

## Dataset provenance
- Source: https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset
- Data type: Synthetic tabular dataset
- Licence: YOUR_CONFIRMED_LICENSE
- Records: 2149
- Columns: 35

## Reserved partitions
- Training: 1504
- Validation: 322
- Test: 323

## Feature configurations
- Full assessment: 32
- Reduced screening: 22

## Training data quality
- Missing values: 0
- Range violations: 143
- IQR flags across features: 0

## Leakage considerations
- Exclude PatientID and DoctorInCharge.
- Review cognitive and symptom availability.
- Correlation does not prove leakage or causation.
- Diagnosis-generation rules may be synthetic.

## Figures
![Class distribution](figures/class_distribution.png)
![Correlation](figures/correlation_heatmap.png)
![Cognitive scores](figures/cognitive_assessments.png)
![Target correlation](figures/target_correlation.png)

## Limitations
- Not a validated clinical diagnostic dataset.
- No longitudinal outcome or prediction horizon.
- No preprocessing or model training performed.
- Detailed EDA restricted to training records.

**Research and educational use only.**