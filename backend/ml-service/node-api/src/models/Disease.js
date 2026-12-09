const mongoose = require('mongoose');
const { DISEASE_STATUS } = require('../utils/constants');

const featureSchema = new mongoose.Schema(
  {
    name: {
      type: String,
      required: [true, 'Feature technical identifier is required.'],
      trim: true,
    },
    displayName: {
      type: String,
      required: [true, 'Feature human-readable display name is required.'],
      trim: true,
    },
    category: {
      type: String,
      enum: ['mean', 'standard_error', 'worst', 'clinical', 'laboratory'],
      default: 'mean',
    },
    unit: {
      type: String,
      default: '',
      trim: true,
    },
    dataType: {
      type: String,
      enum: ['number', 'integer', 'boolean', 'category'],
      default: 'number',
    },
    description: {
      type: String,
      default: '',
    },
    min: {
      type: Number,
      default: null,
    },
    max: {
      type: Number,
      default: null,
    },
    defaultValue: {
      type: Number,
      default: null,
    },
  },
  { _id: false }
);

const diseaseSchema = new mongoose.Schema(
  {
    name: {
      type: String,
      required: [true, 'Disease name is required.'],
      trim: true,
    },
    slug: {
      type: String,
      required: [true, 'Unique disease slug is required.'],
      unique: true,
      lowercase: true,
      trim: true,
      index: true,
    },
    description: {
      type: String,
      required: [true, 'Disease description is required.'],
    },
    datasetInfo: {
      name: { type: String, required: true },
      source: { type: String, required: true },
      totalSamples: { type: Number, required: true },
      featureCount: { type: Number, required: true },
      targetColumn: { type: String, default: 'diagnosis' },
      classes: [
        {
          label: { type: String, required: true },
          value: { type: Number, required: true },
          description: { type: String, default: '' },
        },
      ],
    },
    requiredFeatures: {
      type: [featureSchema],
      required: true,
      validate: {
        validator: function (val) {
          return Array.isArray(val) && val.length > 0;
        },
        message: 'A disease module must require at least one input feature.',
      },
    },
    quantumReduction: {
      method: { type: String, default: 'PCA' },
      targetQubits: { type: Number, default: 4 },
      explainedVarianceRatio: { type: [Number], default: [] },
    },
    status: {
      type: String,
      enum: {
        values: [
          DISEASE_STATUS.ACTIVE,
          DISEASE_STATUS.BETA,
          DISEASE_STATUS.COMING_SOON,
          DISEASE_STATUS.DEPRECATED,
        ],
        message: 'Invalid disease module status.',
      },
      default: DISEASE_STATUS.ACTIVE,
      index: true,
    },
    availableModelTypes: {
      type: [String],
      default: ['classical', 'quantum', 'hybrid'],
    },
    defaultModelSlug: {
      type: String,
      default: null,
    },
  },
  {
    timestamps: true,
  }
);

const Disease = mongoose.model('Disease', diseaseSchema);

module.exports = Disease;

