const asyncHandler = require('express-async-handler');
const predictionService = require('../services/predictionService');
const { predictionRequestSchema } = require('../validators/predictionValidators');
const { RESEARCH_DISCLAIMER } = require('../utils/constants');
const logger = require('../utils/logger');

// ─── POST /api/predictions ────────────────────────────────────────────────────
/**
 * Submit features for ML inference and receive a prediction result.
 * Rate-limited separately to avoid quantum circuit abuse.
 */
const submitPrediction = asyncHandler(async (req, res) => {
  // Validate body via Zod
  const parsed = predictionRequestSchema.safeParse(req.body);
  if (!parsed.success) {
    const details = parsed.error.errors.map((e) => ({
      field: e.path.join('.'),
      message: e.message,
    }));
    return res.status(400).json({
      success: false,
      error: {
        code: 'PREDICTION_VALIDATION_ERROR',
        message: 'Invalid prediction request. Check field values and ensure all 30 WDBC features are provided.',
        details,
      },
      disclaimer: RESEARCH_DISCLAIMER,
    });
  }

  const { diseaseSlug, modelSlug, features, requestExplanation } = parsed.data;

  logger.info(
    `Prediction request: user=${req.user._id} disease=${diseaseSlug} model=${modelSlug} ` +
      `features=${Object.keys(features).length} explanation=${requestExplanation}`
  );

  const { prediction, explanation } = await predictionService.createPrediction({
    userId: req.user._id,
    diseaseSlug,
    modelSlug,
    features,
    requestExplanation,
  });

  return res.status(201).json({
    success: true,
    data: {
      prediction,
      ...(explanation && { explanation }),
    },
    meta: {
      researchNote:
        'Inference results reflect model performance on WDBC test data only. ' +
        'Not validated for clinical diagnosis.',
    },
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

// ─── GET /api/predictions/history ────────────────────────────────────────────
/**
 * Retrieve paginated prediction history for the authenticated user.
 */
const getPredictionHistory = asyncHandler(async (req, res) => {
  const { page, limit, diseaseSlug, modelSlug } = req.query;

  const result = await predictionService.getPredictionHistory(req.user._id, {
    page,
    limit,
    diseaseSlug,
    modelSlug,
  });

  return res.status(200).json({
    success: true,
    data: result,
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

// ─── GET /api/predictions/:id ─────────────────────────────────────────────────
/**
 * Retrieve a single prediction by ID (owner or admin).
 */
const getPredictionById = asyncHandler(async (req, res) => {
  const prediction = await predictionService.getPredictionById(
    req.params.id,
    req.user._id,
    req.user.role
  );

  return res.status(200).json({
    success: true,
    data: { prediction },
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

// ─── DELETE /api/predictions/:id ─────────────────────────────────────────────
/**
 * Delete a prediction by ID (owner or admin).
 */
const deletePrediction = asyncHandler(async (req, res) => {
  const result = await predictionService.deletePrediction(
    req.params.id,
    req.user._id,
    req.user.role
  );

  return res.status(200).json({
    success: true,
    data: result,
    message: 'Prediction record permanently deleted.',
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

// ─── DELETE /api/predictions/history ─────────────────────────────────────────
/**
 * Delete ALL prediction history for the authenticated user (privacy / retention control).
 */
const deleteAllHistory = asyncHandler(async (req, res) => {
  const result = await predictionService.deleteAllUserHistory(req.user._id);

  return res.status(200).json({
    success: true,
    data: result,
    message: 'All prediction history permanently deleted.',
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

module.exports = {
  submitPrediction,
  getPredictionHistory,
  getPredictionById,
  deletePrediction,
  deleteAllHistory,
};

