const mongoose = require('mongoose');
const { MODEL_FRAMEWORKS, MODEL_PARADIGMS } = require('../utils/constants');

const modelRegistrySchema = new mongoose.Schema(
  {
    modelName: {
      type: String,
      required: [true, 'Model name is required.'],
      trim: true,
    },
    slug: {
      type: String,
      required: [true, 'Unique model slug is required.'],
      unique: true,
      lowercase: true,
      trim: true,
      index: true,
    },
    diseaseId: {
      type: mongoose.Schema.Types.ObjectId,
      ref: 'Disease',
      required: false,
    },
    diseaseSlug: {
      type: String,
      required: [true, 'Associated disease slug is required.'],
      index: true,
    },
    modelType: {
      type: String,
      enum: {
        values: [
          MODEL_PARADIGMS.CLASSICAL,
          MODEL_PARADIGMS.QUANTUM,
          MODEL_PARADIGMS.HYBRID,
        ],
        message: 'modelType must be classical, quantum, or hybrid.',
      },
      required: true,
      index: true,
    },
    framework: {
      type: String,
      enum: {
        values: [
          MODEL_FRAMEWORKS.SCIKIT_LEARN,
          MODEL_FRAMEWORKS.XGBOOST,
          MODEL_FRAMEWORKS.QISKIT,
          MODEL_FRAMEWORKS.PENNYLANE,
          MODEL_FRAMEWORKS.PYTORCH,
        ],
        message: 'Unsupported machine learning framework.',
      },
      required: true,
    },
    version: {
      type: String,
      default: '1.0.0',
    },
    checkpointIdentifier: {
      type: String,
      required: true,
    },
    checkpointSha256: {
      type: String,
      default: null,
    },
    classificationThreshold: {
      type: Number,
      default: 0.5,
    },
    architectureDetails: {
      description: { type: String, default: '' },
      layers: { type: [String], default: [] },
      trainableParameters: { type: Number, default: 0 },
      qubits: { type: Number, default: null },
      featureMap: { type: String, default: null },
      ansatz: { type: String, default: null },
      optimizer: { type: String, default: null },
    },
    metrics: {
      accuracy: { type: Number, default: null },
      precision: { type: Number, default: null },
      sensitivity: { type: Number, default: null },
      specificity: { type: Number, default: null },
      f1_score: { type: Number, default: null },
      roc_auc: { type: Number, default: null },
      mcc: { type: Number, default: null },
      average_precision: { type: Number, default: null },
      brier_score: { type: Number, default: null },
      trainingTimeSeconds: { type: Number, default: null },
    },
    confidenceIntervals: {
      type: Map,
      of: {
        lower: Number,
        upper: Number,
      },
      default: {},
    },
    isProductionReady: {
      type: Boolean,
      default: false,
    },
    isFrozen: {
      type: Boolean,
      default: true,
    },
    isActive: {
      type: Boolean,
      default: true,
      index: true,
    },
    isDefault: {
      type: Boolean,
      default: false,
    },
  },
  {
    timestamps: true,
  }
);

const ModelRegistry = mongoose.model('ModelRegistry', modelRegistrySchema);

module.exports = ModelRegistry;

