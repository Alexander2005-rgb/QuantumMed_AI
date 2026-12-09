/**
 * QuantumMed AI Platform Constants
 */

const ROLES = {
  ADMIN: 'admin',
  RESEARCHER: 'researcher',
  USER: 'user',
};

const RESEARCH_DISCLAIMER =
  'QuantumMed AI is an academic machine-learning research platform, not an approved clinical diagnostic system. All predictions, confidence metrics, and explainability representations are intended strictly for scientific research, benchmarking, and educational evaluation.';

const MODEL_FRAMEWORKS = {
  SCIKIT_LEARN: 'scikit-learn',
  XGBOOST: 'xgboost',
  QISKIT: 'qiskit',
  PENNYLANE: 'pennylane',
  PYTORCH: 'pytorch',
};

const MODEL_PARADIGMS = {
  CLASSICAL: 'classical',
  QUANTUM: 'quantum',
  HYBRID: 'hybrid',
};

const DISEASE_STATUS = {
  ACTIVE: 'active',
  BETA: 'beta',
  COMING_SOON: 'coming_soon',
  DEPRECATED: 'deprecated',
};

module.exports = {
  ROLES,
  RESEARCH_DISCLAIMER,
  MODEL_FRAMEWORKS,
  MODEL_PARADIGMS,
  DISEASE_STATUS,
};

