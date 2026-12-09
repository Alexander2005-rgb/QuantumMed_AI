const mongoose = require('mongoose');

/**
 * Prediction schema — stores inference results only.
 * Raw medical feature inputs are NOT persisted by default (privacy by design).
 */
const predictionSchema = new mongoose.Schema(
  {
    // Ownership
    user: {
      type: mongoose.Schema.Types.ObjectId,
      ref: 'User',
      required: [true, 'Prediction must belong to a user.'],
      index: true,
    },

    // Disease module that was targeted
    diseaseSlug: {
      type: String,
      required: [true, 'Disease slug is required.'],
      trim: true,
      index: true,
    },
    diseaseName: {
      type: String,
      required: [true, 'Disease display name is required.'],
      trim: true,
    },

    // Model used for inference
    modelSlug: {
      type: String,
      required: [true, 'Model slug is required.'],
      trim: true,
    },
    modelName: {
      type: String,
      required: [true, 'Model display name is required.'],
      trim: true,
    },
    modelParadigm: {
      type: String,
      enum: ['classical', 'quantum', 'hybrid'],
      required: [true, 'Model paradigm is required.'],
    },
    modelVersion: {
      type: String,
      default: '1.0.0',
    },

    // Inference results
    predictedClass: {
      type: String,
      required: [true, 'Predicted class is required.'],
      trim: true,
    },
    predictionScore: {
      type: Number,
      required: [true, 'Prediction probability score is required.'],
      min: 0,
      max: 1,
    },
    threshold: {
      type: Number,
      default: 0.5,
      min: 0,
      max: 1,
    },
    inferenceTimeMs: {
      type: Number,
      default: null,
    },

    // Preprocessing version fingerprint for reproducibility audit
    preprocessingVersion: {
      type: String,
      default: '1.0.0',
    },

    // Number of features submitted (without storing the values)
    featureCount: {
      type: Number,
      default: null,
    },

    // Optional: ML service status
    mlServiceStatus: {
      type: String,
      enum: ['success', 'error', 'timeout'],
      default: 'success',
    },

    // Optional explanation reference (populated after SHAP call)
    hasExplanation: {
      type: Boolean,
      default: false,
    },
    explanationId: {
      type: mongoose.Schema.Types.ObjectId,
      ref: 'Explanation',
      default: null,
    },
  },
  {
    timestamps: true,
    toJSON: { virtuals: true },
    toObject: { virtuals: true },
  }
);

// Compound index: user + createdAt (most common query pattern)
predictionSchema.index({ user: 1, createdAt: -1 });

// Virtual: confidence (alias for predictionScore as percentage)
predictionSchema.virtual('confidencePct').get(function () {
  return Math.round(this.predictionScore * 10000) / 100;
});

const Prediction = mongoose.model('Prediction', predictionSchema);

module.exports = Prediction;

