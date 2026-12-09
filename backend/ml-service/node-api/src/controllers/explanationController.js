const asyncHandler = require('express-async-handler');
const explanationService = require('../services/explanationService');
const { predictionRequestSchema } = require('../validators/predictionValidators');
const { RESEARCH_DISCLAIMER, ROLES } = require('../utils/constants');
const logger = require('../utils/logger');
const { z } = require('zod');

// ─── Local Explanation Request Schema ─────────────────────────────────────────
const localExplanationSchema = predictionRequestSchema.extend({
  topN: z.number().int().min(1).max(30).optional().default(10),
});

// ─── POST /api/explanations ───────────────────────────────────────────────────
/**
 * Compute a local (per-instance) SHAP explanation.
 * Requires all 30 WDBC feature values, same as a prediction request.
 */
const computeLocalExplanation = asyncHandler(async (req, res) => {
  const parsed = localExplanationSchema.safeParse(req.body);
  if (!parsed.success) {
    const details = parsed.error.errors.map((e) => ({
      field: e.path.join('.'),
      message: e.message,
    }));
    return res.status(400).json({
      success: false,
      error: {
        code: 'EXPLANATION_VALIDATION_ERROR',
        message:
          'Invalid explanation request. Ensure all 30 WDBC features are provided as numbers.',
        details,
      },
      disclaimer: RESEARCH_DISCLAIMER,
    });
  }

  const { diseaseSlug, modelSlug, features, topN } = parsed.data;

  logger.info(
    `Local SHAP request: user=${req.user._id} model=${modelSlug} disease=${diseaseSlug} topN=${topN}`
  );

  const explanation = await explanationService.computeLocalExplanation({
    modelSlug,
    diseaseSlug,
    features,
    topN,
  });

  return res.status(200).json({
    success: true,
    data: { explanation },
    meta: {
      explanationType: 'local',
      researchNote:
        'SHAP values quantify each feature\'s marginal contribution to this specific prediction. ' +
        'They reflect model mathematics, not clinical etiology.',
    },
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

// ─── GET /api/explanations/global/:modelSlug ──────────────────────────────────
/**
 * Retrieve pre-computed global SHAP feature importance for a model.
 * Results are cached in-process for 1 hour.
 * Falls back to static research CSV when ML service is unavailable.
 */
const getGlobalExplanation = asyncHandler(async (req, res) => {
  const { modelSlug } = req.params;
  const { diseaseSlug = 'breast-cancer-wdbc' } = req.query;

  if (!modelSlug || modelSlug.trim().length === 0) {
    return res.status(400).json({
      success: false,
      error: { code: 'MISSING_MODEL_SLUG', message: 'modelSlug path parameter is required.' },
      disclaimer: RESEARCH_DISCLAIMER,
    });
  }

  logger.info(
    `Global SHAP request: user=${req.user._id} model=${modelSlug} disease=${diseaseSlug}`
  );

  const explanation = await explanationService.getGlobalExplanation(modelSlug, diseaseSlug);

  return res.status(200).json({
    success: true,
    data: { explanation },
    meta: {
      explanationType: 'global',
      cacheNote: explanation._fromCache
        ? 'Served from in-process cache (TTL 1 hour).'
        : 'Freshly computed or loaded from research artifacts.',
      researchNote:
        'Global SHAP values represent mean absolute feature contributions across the validation set. ' +
        'Higher values indicate stronger model reliance on that feature.',
    },
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

// ─── DELETE /api/explanations/global/cache/:modelSlug ────────────────────────
/**
 * Invalidate the global SHAP cache for a model (admin only).
 * Forces a fresh computation on the next request.
 */
const invalidateGlobalCache = asyncHandler(async (req, res) => {
  const { modelSlug } = req.params;
  const { diseaseSlug = 'breast-cancer-wdbc' } = req.query;

  const result = explanationService.invalidateGlobalCache(modelSlug, diseaseSlug);

  return res.status(200).json({
    success: true,
    data: result,
    message: result.invalidated
      ? `Cache invalidated for '${modelSlug}'. Next request will recompute.`
      : `No cache entry found for '${modelSlug}'. Nothing to invalidate.`,
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

module.exports = {
  computeLocalExplanation,
  getGlobalExplanation,
  invalidateGlobalCache,
};

