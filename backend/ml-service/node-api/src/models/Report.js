const mongoose = require('mongoose');

/**
 * Report schema — links a prediction to an AI-generated research report artifact.
 */
const reportSchema = new mongoose.Schema(
  {
    user: {
      type: mongoose.Schema.Types.ObjectId,
      ref: 'User',
      required: [true, 'Report must belong to a user.'],
      index: true,
    },

    prediction: {
      type: mongoose.Schema.Types.ObjectId,
      ref: 'Prediction',
      required: [true, 'Report must reference a prediction.'],
      index: true,
    },

    // Report content fields
    title: {
      type: String,
      default: 'QuantumMed AI Research Report',
      trim: true,
    },

    summary: {
      type: String,
      default: null,
    },

    // Serialized SHAP explanation payload (from explanationService)
    explanationSummary: {
      type: mongoose.Schema.Types.Mixed,
      default: null,
    },

    // Global metrics snapshot at report generation time
    modelMetricsSnapshot: {
      type: mongoose.Schema.Types.Mixed,
      default: null,
    },

    // Status tracking
    status: {
      type: String,
      enum: ['pending', 'generated', 'failed'],
      default: 'generated',
    },

    generatedAt: {
      type: Date,
      default: Date.now,
    },
  },
  {
    timestamps: true,
    toJSON: { virtuals: true },
    toObject: { virtuals: true },
  }
);

reportSchema.index({ user: 1, createdAt: -1 });

const Report = mongoose.model('Report', reportSchema);

module.exports = Report;

