const { ROLES, DISEASE_STATUS, MODEL_FRAMEWORKS, MODEL_PARADIGMS } = require('../utils/constants');

const WDBC_FEATURE_NAMES = [
  'radius1', 'texture1', 'perimeter1', 'area1', 'smoothness1',
  'compactness1', 'concavity1', 'concave_points1', 'symmetry1', 'fractal_dimension1',
  'radius2', 'texture2', 'perimeter2', 'area2', 'smoothness2',
  'compactness2', 'concavity2', 'concave_points2', 'symmetry2', 'fractal_dimension2',
  'radius3', 'texture3', 'perimeter3', 'area3', 'smoothness3',
  'compactness3', 'concavity3', 'concave_points3', 'symmetry3', 'fractal_dimension3'
];

function generateWDBCFeatures() {
  const baseMetrics = [
    { name: 'radius', label: 'Radius', unit: 'mm', desc: 'Mean distance from center to points on perimeter' },
    { name: 'texture', label: 'Texture', unit: 'gray-scale', desc: 'Standard deviation of gray-scale values' },
    { name: 'perimeter', label: 'Perimeter', unit: 'mm', desc: 'Perimeter measurement of the cell nucleus core' },
    { name: 'area', label: 'Area', unit: 'mm²', desc: 'Area measurement of the cell nucleus' },
    { name: 'smoothness', label: 'Smoothness', unit: 'ratio', desc: 'Local variation in radius lengths' },
    { name: 'compactness', label: 'Compactness', unit: 'ratio', desc: 'Perimeter² / area - 1.0' },
    { name: 'concavity', label: 'Concavity', unit: 'ratio', desc: 'Severity of concave portions of the contour' },
    { name: 'concave_points', label: 'Concave Points', unit: 'count', desc: 'Number of concave portions of contour' },
    { name: 'symmetry', label: 'Symmetry', unit: 'ratio', desc: 'Nuclear symmetry coefficient' },
    { name: 'fractal_dimension', label: 'Fractal Dimension', unit: 'dimension', desc: 'Coastline approximation - 1.0' }
  ];

  const categories = [
    { suffix: '1', category: 'mean', prefix: 'Mean' },
    { suffix: '2', category: 'standard_error', prefix: 'SE' },
    { suffix: '3', category: 'worst', prefix: 'Worst / Largest' }
  ];

  const features = [];
  categories.forEach(({ suffix, category, prefix }) => {
    baseMetrics.forEach((m) => {
      features.push({
        name: `${m.name}${suffix}`,
        displayName: `${prefix} ${m.label}`,
        category,
        unit: m.unit,
        dataType: 'number',
        description: `${prefix} ${m.desc}`,
        min: null,
        max: null,
        defaultValue: 0,
      });
    });
  });

  return features;
}

const SEED_DISEASES = [
  {
    name: 'Breast Cancer Diagnostic Classification',
    slug: 'breast-cancer-wdbc',
    description:
      'Multi-parametric nuclear morphometry classification for early detection and benign vs malignant discrimination using the Wisconsin Diagnostic Breast Cancer (WDBC) dataset.',
    datasetInfo: {
      name: 'Wisconsin Diagnostic Breast Cancer',
      source: 'UCI Machine Learning Repository',
      totalSamples: 569,
      featureCount: 30,
      targetColumn: 'diagnosis',
      classes: [
        { label: 'Benign', value: 0, description: 'Non-cancerous breast tissue mass' },
        { label: 'Malignant', value: 1, description: 'Malignant neoplastic carcinoma' }
      ]
    },
    requiredFeatures: generateWDBCFeatures(),
    quantumReduction: {
      method: 'PCA',
      targetQubits: 4,
      explainedVarianceRatio: [
        0.43692469724820254,
        0.19226383110687367,
        0.09744727505366668,
        0.06670316450403499
      ]
    },
    status: DISEASE_STATUS.ACTIVE,
    availableModelTypes: ['classical', 'quantum', 'hybrid'],
    defaultModelSlug: 'classical-dnn'
  },
  {
    name: 'Coronary Heart Disease Risk Assessment',
    slug: 'heart-disease',
    description:
      'Cardiovascular risk stratification based on clinical electrocardiographic and hemodynamic biomarkers. (Pipeline under active scientific validation).',
    datasetInfo: {
      name: 'Cleveland Heart Disease Dataset',
      source: 'UCI Machine Learning Repository',
      totalSamples: 303,
      featureCount: 14,
      targetColumn: 'target',
      classes: [
        { label: 'Normal / Low Risk', value: 0, description: 'Absence of significant coronary stenosis' },
        { label: 'Significant Stenosis', value: 1, description: 'Coronary artery disease presence' }
      ]
    },
    requiredFeatures: [
      { name: 'age', displayName: 'Patient Age', category: 'clinical', unit: 'years', dataType: 'number', description: 'Patient biological age' },
      { name: 'chol', displayName: 'Serum Cholesterol', category: 'laboratory', unit: 'mg/dl', dataType: 'number', description: 'Total fasting serum cholesterol' },
      { name: 'trestbps', displayName: 'Resting Blood Pressure', category: 'clinical', unit: 'mm Hg', dataType: 'number', description: 'Resting systolic blood pressure' },
      { name: 'thalach', displayName: 'Max Heart Rate', category: 'clinical', unit: 'bpm', dataType: 'number', description: 'Maximum exercise heart rate achieved' }
    ],
    quantumReduction: {
      method: 'PCA',
      targetQubits: 4,
      explainedVarianceRatio: []
    },
    status: DISEASE_STATUS.COMING_SOON,
    availableModelTypes: ['classical', 'quantum'],
    defaultModelSlug: null
  },
  {
    name: 'Type-2 Diabetes Onset Risk',
    slug: 'diabetes-risk',
    description:
      'Metabolic prognostic screening based on glucose tolerance and physiological metrics. (Pipeline under development).',
    datasetInfo: {
      name: 'Pima Indians Diabetes Database',
      source: 'National Institute of Diabetes and Digestive and Kidney Diseases',
      totalSamples: 768,
      featureCount: 8,
      targetColumn: 'Outcome',
      classes: [
        { label: 'Non-Diabetic', value: 0, description: 'Negative glucose tolerance test' },
        { label: 'Diabetic', value: 1, description: 'Confirmed clinical diabetes mellitus' }
      ]
    },
    requiredFeatures: [
      { name: 'glucose', displayName: 'Plasma Glucose', category: 'laboratory', unit: 'mg/dL', dataType: 'number', description: '2-hour oral glucose tolerance test' },
      { name: 'bmi', displayName: 'Body Mass Index', category: 'clinical', unit: 'kg/m²', dataType: 'number', description: 'Weight in kg/(height in m)²' },
      { name: 'insulin', displayName: '2-Hour Serum Insulin', category: 'laboratory', unit: 'mu U/ml', dataType: 'number', description: 'Fasting 2-hour insulin' }
    ],
    quantumReduction: {
      method: 'PCA',
      targetQubits: 4,
      explainedVarianceRatio: []
    },
    status: DISEASE_STATUS.COMING_SOON,
    availableModelTypes: ['classical', 'hybrid'],
    defaultModelSlug: null
  }
];

const SEED_MODELS = [
  {
    modelName: 'Classical Deep Neural Network',
    slug: 'classical-dnn',
    diseaseSlug: 'breast-cancer-wdbc',
    modelType: MODEL_PARADIGMS.CLASSICAL,
    framework: MODEL_FRAMEWORKS.PYTORCH,
    version: '1.0.0',
    checkpointIdentifier: 'selected_model.pth',
    checkpointSha256: 'da6cf381f675565cb523d13446a21e5622cfcdc7a2292e7b1c8bafd1d9056cb2',
    classificationThreshold: 0.5,
    architectureDetails: {
      description: 'Fully connected 4-layer Deep Neural Network with BatchNorm, Dropout(0.2) and GELU activations',
      layers: ['Linear(30, 64)', 'BatchNorm1d', 'Dropout(0.2)', 'Linear(64, 32)', 'Linear(32, 1)'],
      trainableParameters: 4129,
      qubits: null,
      optimizer: 'AdamW (lr=0.001)'
    },
    metrics: {
      accuracy: 0.9767,
      precision: 1.0,
      sensitivity: 0.9375,
      specificity: 1.0,
      f1_score: 0.9677,
      roc_auc: 1.0,
      mcc: 0.9508,
      average_precision: 1.0,
      brier_score: 0.0168,
      trainingTimeSeconds: 12.4
    },
    confidenceIntervals: {
      accuracy: { lower: 0.9419, upper: 1.0 },
      sensitivity: { lower: 0.8438, upper: 1.0 },
      specificity: { lower: 1.0, upper: 1.0 },
      f1_score: { lower: 0.9153, upper: 1.0 },
      roc_auc: { lower: 0.9999, upper: 1.0 }
    },
    isProductionReady: true,
    isFrozen: true,
    isActive: true,
    isDefault: true
  },
  {
    modelName: 'Hybrid CQC Neural Network',
    slug: 'hybrid-cqc',
    diseaseSlug: 'breast-cancer-wdbc',
    modelType: MODEL_PARADIGMS.HYBRID,
    framework: MODEL_FRAMEWORKS.PYTORCH,
    version: '1.0.0',
    checkpointIdentifier: 'hybrid_cqc_best.pth',
    classificationThreshold: 0.5,
    architectureDetails: {
      description: 'Classical-Quantum-Classical pipeline: Classical compression -> 4-Qubit Variational Quantum Layer -> Classical readout',
      layers: ['Linear(30, 4)', 'QuantumCircuit(4 qubits, AngleEmbedding + StronglyEntangling)', 'Linear(4, 1)'],
      trainableParameters: 245,
      qubits: 4,
      featureMap: 'AngleEmbedding',
      ansatz: 'StronglyEntanglingLayers',
      optimizer: 'Adam (lr=0.01)'
    },
    metrics: {
      accuracy: 0.9500,
      precision: 0.9655,
      sensitivity: 0.9188,
      specificity: 0.9811,
      f1_score: 0.9545,
      roc_auc: 0.9914,
      mcc: 0.9021,
      average_precision: 0.9882,
      trainingTimeSeconds: 42.1
    },
    isProductionReady: true,
    isFrozen: true,
    isActive: true,
    isDefault: false
  },
  {
    modelName: 'PennyLane Quantum Neural Network',
    slug: 'pennylane-qnn',
    diseaseSlug: 'breast-cancer-wdbc',
    modelType: MODEL_PARADIGMS.QUANTUM,
    framework: MODEL_FRAMEWORKS.PENNYLANE,
    version: '1.0.0',
    checkpointIdentifier: 'pennylane_qnn_best.pth',
    classificationThreshold: 0.5,
    architectureDetails: {
      description: '4-qubit Parameterized Quantum Circuit with Angle Embedding and 2 layers of Strongly Entangling Gates',
      layers: ['AngleEmbedding(4)', 'StronglyEntanglingLayers(2, 4)', 'Expectation(PauliZ(0))'],
      trainableParameters: 24,
      qubits: 4,
      featureMap: 'AngleEmbedding',
      ansatz: 'StronglyEntanglingLayers',
      optimizer: 'Adam'
    },
    metrics: {
      accuracy: 0.9500,
      precision: 1.0,
      sensitivity: 0.8667,
      specificity: 1.0,
      f1_score: 0.9286,
      roc_auc: 0.9947,
      mcc: 0.8958,
      average_precision: 0.9922,
      trainingTimeSeconds: 31.8
    },
    isProductionReady: true,
    isFrozen: true,
    isActive: true,
    isDefault: false
  },
  {
    modelName: 'Quantum Support Vector Machine (QSVM)',
    slug: 'qsvm',
    diseaseSlug: 'breast-cancer-wdbc',
    modelType: MODEL_PARADIGMS.QUANTUM,
    framework: MODEL_FRAMEWORKS.QISKIT,
    version: '1.0.0',
    checkpointIdentifier: 'qsvm_experiment_001.model',
    classificationThreshold: 0.5,
    architectureDetails: {
      description: 'Qiskit QSVC utilizing quantum kernel matrix estimation with 4-qubit ZZFeatureMap (reps=1)',
      qubits: 4,
      featureMap: 'ZZFeatureMap(reps=1)',
      optimizer: 'FidelityQuantumKernel'
    },
    metrics: {
      accuracy: 0.8000,
      precision: 0.8182,
      sensitivity: 0.6000,
      specificity: 0.9200,
      f1_score: 0.6923,
      roc_auc: 0.9147,
      mcc: 0.5638,
      trainingTimeSeconds: 8.92
    },
    isProductionReady: true,
    isFrozen: true,
    isActive: true,
    isDefault: false
  },
  {
    modelName: 'Variational Quantum Classifier (VQC)',
    slug: 'vqc',
    diseaseSlug: 'breast-cancer-wdbc',
    modelType: MODEL_PARADIGMS.QUANTUM,
    framework: MODEL_FRAMEWORKS.QISKIT,
    version: '1.0.0',
    checkpointIdentifier: 'vqc_experiment_001.model',
    classificationThreshold: 0.5,
    architectureDetails: {
      description: 'Qiskit VQC with ZZFeatureMap and RealAmplitudes ansatz trained using COBYLA optimizer (30 iters)',
      qubits: 4,
      featureMap: 'ZZFeatureMap(reps=1)',
      ansatz: 'RealAmplitudes(reps=1)',
      optimizer: 'COBYLA (maxiter=30)'
    },
    metrics: {
      accuracy: 0.5500,
      precision: 0.4211,
      sensitivity: 0.5333,
      specificity: 0.5600,
      f1_score: 0.4706,
      roc_auc: 0.6640,
      mcc: 0.0905,
      trainingTimeSeconds: 4.76
    },
    isProductionReady: true,
    isFrozen: true,
    isActive: true,
    isDefault: false
  },
  {
    modelName: 'Logistic Regression Baseline',
    slug: 'logistic-regression',
    diseaseSlug: 'breast-cancer-wdbc',
    modelType: MODEL_PARADIGMS.CLASSICAL,
    framework: MODEL_FRAMEWORKS.SCIKIT_LEARN,
    version: '1.0.0',
    checkpointIdentifier: 'logistic_regression.joblib',
    classificationThreshold: 0.5,
    architectureDetails: {
      description: 'L2-regularized Logistic Regression on 30 standard-scaled features',
      trainableParameters: 31,
      optimizer: 'L-BFGS'
    },
    metrics: {
      accuracy: 0.9647,
      precision: 1.0,
      sensitivity: 0.9063,
      specificity: 1.0,
      f1_score: 0.9508,
      roc_auc: 0.9965,
      mcc: 0.9261,
      trainingTimeSeconds: 0.15
    },
    isProductionReady: true,
    isFrozen: true,
    isActive: true,
    isDefault: false
  },
  {
    modelName: 'Support Vector Machine (RBF)',
    slug: 'svm',
    diseaseSlug: 'breast-cancer-wdbc',
    modelType: MODEL_PARADIGMS.CLASSICAL,
    framework: MODEL_FRAMEWORKS.SCIKIT_LEARN,
    version: '1.0.0',
    checkpointIdentifier: 'svm.joblib',
    classificationThreshold: 0.5,
    architectureDetails: {
      description: 'C-SVM with Radial Basis Function (RBF) kernel with probability calibration',
      optimizer: 'SMO'
    },
    metrics: {
      accuracy: 0.9529,
      precision: 1.0,
      sensitivity: 0.8750,
      specificity: 1.0,
      f1_score: 0.9333,
      roc_auc: 0.9959,
      mcc: 0.9020,
      trainingTimeSeconds: 0.22
    },
    isProductionReady: true,
    isFrozen: true,
    isActive: true,
    isDefault: false
  },
  {
    modelName: 'Random Forest Ensemble',
    slug: 'random-forest',
    diseaseSlug: 'breast-cancer-wdbc',
    modelType: MODEL_PARADIGMS.CLASSICAL,
    framework: MODEL_FRAMEWORKS.SCIKIT_LEARN,
    version: '1.0.0',
    checkpointIdentifier: 'random_forest.joblib',
    classificationThreshold: 0.5,
    architectureDetails: {
      description: '100 Gini-impurity decision trees with bootstrap aggregation',
      trainableParameters: 100
    },
    metrics: {
      accuracy: 0.9647,
      precision: 1.0,
      sensitivity: 0.9063,
      specificity: 1.0,
      f1_score: 0.9508,
      roc_auc: 0.9956,
      mcc: 0.9261,
      trainingTimeSeconds: 0.58
    },
    isProductionReady: true,
    isFrozen: true,
    isActive: true,
    isDefault: false
  },
  {
    modelName: 'XGBoost Gradient Boosted Trees',
    slug: 'xgboost',
    diseaseSlug: 'breast-cancer-wdbc',
    modelType: MODEL_PARADIGMS.CLASSICAL,
    framework: MODEL_FRAMEWORKS.XGBOOST,
    version: '1.0.0',
    checkpointIdentifier: 'xgboost.joblib',
    classificationThreshold: 0.5,
    architectureDetails: {
      description: 'Extreme Gradient Boosting with regularized objective and depth-limited trees',
      trainableParameters: 100
    },
    metrics: {
      accuracy: 0.9647,
      precision: 1.0,
      sensitivity: 0.9063,
      specificity: 1.0,
      f1_score: 0.9508,
      roc_auc: 0.9917,
      mcc: 0.9261,
      trainingTimeSeconds: 0.45
    },
    isProductionReady: true,
    isFrozen: true,
    isActive: true,
    isDefault: false
  }
];

module.exports = {
  WDBC_FEATURE_NAMES,
  SEED_DISEASES,
  SEED_MODELS,
};

