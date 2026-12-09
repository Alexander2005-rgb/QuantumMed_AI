// Sample cardiovascular datasets for demonstration and validation

export const SAMPLE_CARDIO_HEALTHY = {
  age_years: 48.0,
  height: 168.0,
  weight: 65.0,
  ap_hi: 115.0,
  ap_lo: 75.0,
  gender: 1, // 1: Female, 2: Male
  cholesterol: 1, // 1: Normal, 2: Above Normal, 3: Well Above Normal
  gluc: 1, // 1: Normal, 2: Above Normal, 3: Well Above Normal
  smoke: 0,
  alco: 0,
  active: 1,
};

export const SAMPLE_CARDIO_HIGH_RISK = {
  age_years: 59.0,
  height: 172.0,
  weight: 88.0,
  ap_hi: 155.0,
  ap_lo: 95.0,
  gender: 2,
  cholesterol: 3,
  gluc: 2,
  smoke: 1,
  alco: 1,
  active: 0,
};

export const CARDIO_FEATURES_META = [
  {
    key: 'age_years',
    label: 'Age',
    category: 'personal',
    unit: 'years',
    min: 18,
    max: 100,
    step: 1,
    desc: 'Patient chronological age in years',
  },
  {
    key: 'gender',
    label: 'Gender',
    category: 'personal',
    type: 'select',
    options: [
      { label: 'Female (Code 1)', value: 1 },
      { label: 'Male (Code 2)', value: 2 },
    ],
    desc: 'Biological sex as coded in cardiovascular dataset',
  },
  {
    key: 'height',
    label: 'Height',
    category: 'personal',
    unit: 'cm',
    min: 120,
    max: 220,
    step: 1,
    desc: 'Patient standing height in centimeters',
  },
  {
    key: 'weight',
    label: 'Weight',
    category: 'personal',
    unit: 'kg',
    min: 30,
    max: 200,
    step: 0.5,
    desc: 'Patient body weight in kilograms',
  },
  {
    key: 'ap_hi',
    label: 'Systolic Blood Pressure (ap_hi)',
    category: 'clinical',
    unit: 'mmHg',
    min: 70,
    max: 240,
    step: 1,
    desc: 'Arterial blood pressure during cardiac ventricular contraction',
  },
  {
    key: 'ap_lo',
    label: 'Diastolic Blood Pressure (ap_lo)',
    category: 'clinical',
    unit: 'mmHg',
    min: 40,
    max: 160,
    step: 1,
    desc: 'Arterial blood pressure between cardiac ventricular beats',
  },
  {
    key: 'cholesterol',
    label: 'Serum Cholesterol',
    category: 'clinical',
    type: 'select',
    options: [
      { label: '1 - Normal (<200 mg/dL)', value: 1 },
      { label: '2 - Above Normal (200-239 mg/dL)', value: 2 },
      { label: '3 - Well Above Normal (≥240 mg/dL)', value: 3 },
    ],
    desc: 'Fasting lipid panel category',
  },
  {
    key: 'gluc',
    label: 'Glucose Level',
    category: 'clinical',
    type: 'select',
    options: [
      { label: '1 - Normal (<100 mg/dL)', value: 1 },
      { label: '2 - Above Normal (100-125 mg/dL)', value: 2 },
      { label: '3 - Well Above Normal (≥126 mg/dL)', value: 3 },
    ],
    desc: 'Fasting blood glucose category',
  },
  {
    key: 'smoke',
    label: 'Tobacco Smoking',
    category: 'lifestyle',
    type: 'select',
    options: [
      { label: '0 - Non-smoker', value: 0 },
      { label: '1 - Current or Regular Smoker', value: 1 },
    ],
    desc: 'Regular cigarette or tobacco smoking status',
  },
  {
    key: 'alco',
    label: 'Alcohol Intake',
    category: 'lifestyle',
    type: 'select',
    options: [
      { label: '0 - Non-drinker / Rare', value: 0 },
      { label: '1 - Regular Alcohol Consumption', value: 1 },
    ],
    desc: 'Frequent or high-volume alcohol consumption',
  },
  {
    key: 'active',
    label: 'Physical Activity',
    category: 'lifestyle',
    type: 'select',
    options: [
      { label: '0 - Sedentary / Inactive', value: 0 },
      { label: '1 - Physically Active (≥30 min daily)', value: 1 },
    ],
    desc: 'Regular engagement in moderate-to-vigorous physical activity',
  },
];
