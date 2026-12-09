const mongoose = require('mongoose');
const Prediction = require('../models/Prediction');
const mlService = require('./mlService');
const { getAllDiseases, getDiseaseByIdOrSlug } = require('./diseaseService');
const { getAllModels, getModelByIdOrSlug } = require('./modelService');
const logger = require('../utils/logger');

// ─── Helpers ──────────────────────────────────────────────────────────────────

/**
 * Validate that the requested disease slug exists and is active.
 * Uses in-memory fallback when MongoDB is unavailable.
 */
async function validateDisease(diseaseSlug) {
  const disease = await getDiseaseByIdOrSlug(diseaseSlug);
  if (!disease) {
    const err = new Error(`Disease module '${diseaseSlug}' was not found in registry.`);
    err.statusCode = 404;
    err.code = 'DISEASE_NOT_FOUND';
    throw err;
  }
  if (disease.status !== 'active') {
    const err = new Error(
      `Disease module '${diseaseSlug}' is not currently active (status: ${disease.status}).`
    );
    err.statusCode = 400;
    err.code = 'DISEASE_NOT_ACTIVE';
    throw err;
  }
  return disease;
}

/**
 * Validate that the requested model slug exists and is active.
 */
async function validateModel(modelSlug, diseaseSlug) {
  const model = await getModelByIdOrSlug(modelSlug);
  if (!model) {
    const err = new Error(`Model '${modelSlug}' was not found in registry.`);
    err.statusCode = 404;
    err.code = 'MODEL_NOT_FOUND';
    throw err;
  }
  if (!model.isActive) {
    const err = new Error(
      `Model '${modelSlug}' is not currently active and cannot accept inference requests.`
    );
    err.statusCode = 400;
    err.code = 'MODEL_NOT_ACTIVE';
    throw err;
  }
  if (model.diseaseSlug && model.diseaseSlug !== diseaseSlug) {
    const err = new Error(
      `Model '${modelSlug}' is not associated with disease '${diseaseSlug}'.`
    );
    err.statusCode = 400;
    err.code = 'MODEL_DISEASE_MISMATCH';
    throw err;
  }
  return model;
}

// ─── Main Service Functions ───────────────────────────────────────────────────

/**
 * Run an ML inference prediction and persist the result.
 *
 * @param {object} params
 * @param {string} params.userId       - Authenticated user's MongoDB ObjectId
 * @param {string} params.diseaseSlug
 * @param {string} params.modelSlug
 * @param {object} params.features     - 30 WDBC feature key→value pairs
 * @param {boolean} [params.requestExplanation=false]
 * @returns {Promise<{prediction: Prediction, explanation: object|null}>}
 */
async function createPrediction({ userId, diseaseSlug, modelSlug, features, requestExplanation = false }) {
  // 1. Validate disease and model
  const disease = await validateDisease(diseaseSlug);
  const model = await validateModel(modelSlug, diseaseSlug);

  // 2. Run inference through ML microservice (no retry on quantum circuits)
  let inferenceResult;
  try {
    inferenceResult = await mlService.runInference({
      model_slug: modelSlug,
      disease_slug: diseaseSlug,
      features,
    });
  } catch (err) {
    logger.error(`Inference failed: model=${modelSlug} disease=${diseaseSlug}`, {
      errorCode: err.code,
      message: err.message,
    });
    throw err;
  }

  const {
    predicted_class,
    probability,
    threshold,
    inference_time_ms,
    preprocessing_version,
  } = inferenceResult;

  // 3. Persist prediction (raw features are NOT stored — privacy by design)
  let savedPrediction = null;
  if (mongoose.connection.readyState === 1) {
    const finalModelName =
      model.modelName || model.name || (modelSlug === 'classical-dnn' ? 'Classical Deep Neural Network' : modelSlug);
    const finalDiseaseName =
      disease.name || (diseaseSlug === 'breast-cancer-wdbc' ? 'Breast Cancer Diagnostic Classification' : diseaseSlug);
    const finalModelParadigm = model.modelType || model.modelParadigm || 'classical';

    savedPrediction = await Prediction.create({
      user: userId,
      diseaseSlug: disease.slug || diseaseSlug,
      diseaseName: finalDiseaseName,
      modelSlug: model.slug || modelSlug,
      modelName: finalModelName,
      modelParadigm: finalModelParadigm,
      modelVersion: model.version || '1.0.0',
      predictedClass: predicted_class,
      predictionScore: probability,
      threshold: threshold ?? 0.5,
      inferenceTimeMs: inference_time_ms ?? null,
      preprocessingVersion: preprocessing_version || '1.0.0',
      featureCount: Object.keys(features).length,
      mlServiceStatus: 'success',
    });
  }

  // 4. Optionally fetch a local SHAP explanation
  let explanation = null;
  if (requestExplanation) {
    try {
      explanation = await mlService.requestExplanation({
        model_slug: modelSlug,
        disease_slug: diseaseSlug,
        features,
        explanation_type: 'local',
      });

      // Mark prediction as having an explanation
      if (savedPrediction) {
        savedPrediction.hasExplanation = true;
        await savedPrediction.save();
      }
    } catch (explanationErr) {
      logger.warn(
        `SHAP explanation failed for model=${modelSlug} — prediction still returned.`,
        { error: explanationErr.message }
      );
      // Non-fatal: explanation failure does not invalidate the prediction
    }
  }

  return {
    prediction: savedPrediction
      ? savedPrediction.toJSON()
      : _buildEphemeralPrediction({ userId, disease, model, inferenceResult, features }),
    explanation,
  };
}

/**
 * When MongoDB is unavailable, build an ephemeral prediction response
 * that is structurally identical to a saved Prediction document.
 */
function _buildEphemeralPrediction({ userId, disease, model, inferenceResult, features }) {
  const finalModelName =
    model.modelName || model.name || (model.slug === 'classical-dnn' ? 'Classical Deep Neural Network' : model.slug);
  const finalDiseaseName = disease.name || 'Breast Cancer Diagnostic Classification';
  const finalModelParadigm = model.modelType || model.modelParadigm || 'classical';

  return {
    _id: null,
    user: userId,
    diseaseSlug: disease.slug || 'breast-cancer-wdbc',
    diseaseName: finalDiseaseName,
    modelSlug: model.slug || 'classical-dnn',
    modelName: finalModelName,
    modelParadigm: finalModelParadigm,
    modelVersion: model.version || '1.0.0',
    predictedClass: inferenceResult.predicted_class,
    predictionScore: inferenceResult.probability,
    confidencePct: Math.round(inferenceResult.probability * 10000) / 100,
    threshold: inferenceResult.threshold ?? 0.5,
    inferenceTimeMs: inferenceResult.inference_time_ms ?? null,
    preprocessingVersion: inferenceResult.preprocessing_version || '1.0.0',
    featureCount: Object.keys(features).length,
    mlServiceStatus: 'success',
    hasExplanation: false,
    explanationId: null,
    createdAt: new Date().toISOString(),
    updatedAt: new Date().toISOString(),
    _ephemeral: true,
    _note: 'Result not persisted — MongoDB connection unavailable.',
  };
}

/**
 * Fetch paginated prediction history for a user.
 *
 * @param {string} userId
 * @param {object} options
 * @param {number} options.page    - 1-indexed page number
 * @param {number} options.limit   - Records per page (max 50)
 * @param {string} [options.diseaseSlug]
 * @param {string} [options.modelSlug]
 * @returns {Promise<{predictions: Prediction[], total: number, page: number, pages: number}>}
 */
async function getPredictionHistory(
  userId,
  { page = 1, limit = 20, diseaseSlug, modelSlug, configuration, modelVersion, startDate, endDate } = {}
) {
  const safePage = Math.max(1, parseInt(page, 10) || 1);
  const safeLimit = Math.min(50, Math.max(1, parseInt(limit, 10) || 20));
  const skip = (safePage - 1) * safeLimit;

  if (mongoose.connection.readyState !== 1) {
    return { predictions: [], total: 0, page: safePage, pages: 0, _note: 'MongoDB unavailable.' };
  }

  const query = { user: userId };
  if (diseaseSlug) query.diseaseSlug = diseaseSlug;
  if (modelSlug) query.modelSlug = modelSlug;
  if (configuration) query.configuration = configuration;
  if (modelVersion) query.modelVersion = modelVersion;
  if (startDate || endDate) {
    query.createdAt = {};
    if (startDate) query.createdAt.$gte = new Date(startDate);
    if (endDate) query.createdAt.$lte = new Date(endDate);
  }

  const [predictions, total] = await Promise.all([
    Prediction.find(query).sort({ createdAt: -1 }).skip(skip).limit(safeLimit),
    Prediction.countDocuments(query),
  ]);

  return {
    predictions: predictions.map((p) => p.toJSON()),
    total,
    page: safePage,
    limit: safeLimit,
    pages: Math.ceil(total / safeLimit),
  };
}

/**
 * Delete all prediction history for a specific user (retention & privacy control).
 */
async function deleteAllUserHistory(userId) {
  if (mongoose.connection.readyState !== 1) {
    return { deletedCount: 0, _note: 'MongoDB unavailable.' };
  }
  const result = await Prediction.deleteMany({ user: userId });
  return { deletedCount: result.deletedCount || 0 };
}

/**
 * Get a single prediction by ID, ensuring ownership.
 *
 * @param {string} predictionId
 * @param {string} userId
 * @param {string} userRole
 */
async function getPredictionById(predictionId, userId, userRole) {
  if (mongoose.connection.readyState !== 1) {
    const err = new Error('Prediction history is unavailable — database not connected.');
    err.statusCode = 503;
    err.code = 'DB_UNAVAILABLE';
    throw err;
  }

  if (!mongoose.isValidObjectId(predictionId)) {
    const err = new Error(`'${predictionId}' is not a valid prediction ID.`);
    err.statusCode = 400;
    err.code = 'INVALID_PREDICTION_ID';
    throw err;
  }

  const prediction = await Prediction.findById(predictionId);

  if (!prediction) {
    const err = new Error('Prediction record not found.');
    err.statusCode = 404;
    err.code = 'PREDICTION_NOT_FOUND';
    throw err;
  }

  // Ownership check: admins can see all; others only their own
  if (userRole !== 'admin' && prediction.user.toString() !== userId.toString()) {
    const err = new Error('You do not have permission to access this prediction.');
    err.statusCode = 403;
    err.code = 'FORBIDDEN_NOT_OWNER';
    throw err;
  }

  return prediction.toJSON();
}

/**
 * Soft-delete (hard-delete) a prediction by ID, ensuring ownership.
 *
 * @param {string} predictionId
 * @param {string} userId
 * @param {string} userRole
 */
async function deletePrediction(predictionId, userId, userRole) {
  if (mongoose.connection.readyState !== 1) {
    const err = new Error('Cannot delete prediction — database not connected.');
    err.statusCode = 503;
    err.code = 'DB_UNAVAILABLE';
    throw err;
  }

  if (!mongoose.isValidObjectId(predictionId)) {
    const err = new Error(`'${predictionId}' is not a valid prediction ID.`);
    err.statusCode = 400;
    err.code = 'INVALID_PREDICTION_ID';
    throw err;
  }

  const prediction = await Prediction.findById(predictionId);

  if (!prediction) {
    const err = new Error('Prediction record not found.');
    err.statusCode = 404;
    err.code = 'PREDICTION_NOT_FOUND';
    throw err;
  }

  if (userRole !== 'admin' && prediction.user.toString() !== userId.toString()) {
    const err = new Error('You do not have permission to delete this prediction.');
    err.statusCode = 403;
    err.code = 'FORBIDDEN_NOT_OWNER';
    throw err;
  }

  await Prediction.findByIdAndDelete(predictionId);
  return { deleted: true, id: predictionId };
}

module.exports = {
  createPrediction,
  getPredictionHistory,
  getPredictionById,
  deletePrediction,
  deleteAllUserHistory,
};
