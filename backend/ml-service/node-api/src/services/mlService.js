const axios = require('axios');
const env = require('../config/env');
const logger = require('../utils/logger');

// ─── Axios Instance ───────────────────────────────────────────────────────────
const mlClient = axios.create({
  baseURL: env.ML_SERVICE_URL,
  timeout: env.ML_SERVICE_TIMEOUT_MS,
  headers: {
    'Content-Type': 'application/json',
    // Internal service token — NEVER logged or forwarded to clients
    'X-Internal-Token': env.ML_SERVICE_TOKEN,
  },
});

// ─── Response Interceptor: Normalize FastAPI errors into Node.js AppErrors ───
mlClient.interceptors.response.use(
  (response) => response,
  (error) => {
    const upstream = error.response;

    if (error.code === 'ECONNABORTED' || error.code === 'ETIMEDOUT') {
      const timeoutErr = new Error(
        `ML service timed out after ${env.ML_SERVICE_TIMEOUT_MS}ms. ` +
          'Quantum circuit inference may need more time — please retry.'
      );
      timeoutErr.statusCode = 504;
      timeoutErr.code = 'ML_SERVICE_TIMEOUT';
      return Promise.reject(timeoutErr);
    }

    if (!upstream) {
      const connErr = new Error(
        'ML inference microservice is unreachable. ' +
          `Ensure the Python FastAPI service is running at ${env.ML_SERVICE_URL}.`
      );
      connErr.statusCode = 503;
      connErr.code = 'ML_SERVICE_UNAVAILABLE';
      return Promise.reject(connErr);
    }

    // Map FastAPI HTTP status codes to Node.js response codes
    const statusMap = {
      400: { statusCode: 400, code: 'ML_INVALID_INPUT' },
      401: { statusCode: 500, code: 'ML_AUTH_MISCONFIGURED' },
      403: { statusCode: 500, code: 'ML_AUTH_MISCONFIGURED' },
      404: { statusCode: 400, code: 'ML_MODEL_NOT_FOUND' },
      422: { statusCode: 400, code: 'ML_VALIDATION_ERROR' },
      500: { statusCode: 502, code: 'ML_INFERENCE_FAILED' },
    };

    const mapped = statusMap[upstream.status] || { statusCode: 502, code: 'ML_UPSTREAM_ERROR' };
    let detail = upstream.data?.detail || upstream.data?.message;

    // Handle Pydantic validation error objects/arrays safely
    if (Array.isArray(detail)) {
      detail = detail.map((d) => d.msg || (typeof d === 'object' ? JSON.stringify(d) : String(d))).join('; ');
    } else if (typeof detail === 'object' && detail !== null) {
      detail = JSON.stringify(detail);
    } else if (!detail) {
      detail = `ML service responded with status ${upstream.status}`;
    }

    const appErr = new Error(detail);
    appErr.statusCode = mapped.statusCode;
    appErr.code = mapped.code;
    return Promise.reject(appErr);
  }
);

// ─── Service Methods ──────────────────────────────────────────────────────────

/**
 * Check health of the Python ML microservice.
 * @returns {Promise<{status: string, models_loaded: number}>}
 */
async function checkMLServiceHealth() {
  const response = await mlClient.get('/internal/health');
  return response.data;
}

/**
 * Retrieve available models from the ML service.
 * @returns {Promise<Array>}
 */
async function getMLModels() {
  const response = await mlClient.get('/internal/models');
  return response.data;
}

/**
 * Run inference on the ML service.
 * NOTE: Do NOT retry on inference requests — quantum circuits are expensive
 * and duplicate runs cause inconsistent state.
 *
 * @param {object} params
 * @param {string} params.model_slug   - Model identifier matching ML service registry
 * @param {string} params.disease_slug - Disease module identifier
 * @param {object} params.features     - Feature key→value dict (WDBC 30 features)
 * @returns {Promise<{predicted_class, probability, threshold, inference_time_ms, model_name, preprocessing_version}>}
 */
async function runInference({ model_slug, disease_slug, features }) {
  logger.info(`ML inference request: model=${model_slug} disease=${disease_slug}`);

  const response = await mlClient.post('/internal/predict', {
    model_slug,
    disease_slug,
    features,
    raw_features: features,
  });

  const data = response.data;
  const score = data.prediction_score ?? data.probability ?? 0.5;
  const label = data.predicted_label || (data.predicted_class === 1 ? 'Malignant' : 'Benign');

  logger.info(
    `ML inference complete: model=${model_slug} class=${label} ` +
      `score=${score.toFixed(4)} time=${data.inference_time_ms}ms`
  );

  return {
    ...data,
    predicted_class: label,
    probability: score,
  };
}

/**
 * Request a SHAP explanation for a prediction.
 * @param {object} params
 * @param {string} params.model_slug
 * @param {string} params.disease_slug
 * @param {object} params.features
 * @param {string} [params.explanation_type] - 'local' | 'global'
 * @returns {Promise<object>} SHAP explanation payload
 */
async function requestExplanation({ model_slug, disease_slug, features, explanation_type = 'local' }) {
  logger.info(`ML explanation request: model=${model_slug} type=${explanation_type}`);

  const response = await mlClient.post('/internal/explain', {
    model_slug,
    disease_slug,
    features,
    raw_features: features,
    explanation_type,
  });

  return response.data;
}

module.exports = {
  checkMLServiceHealth,
  getMLModels,
  runInference,
  requestExplanation,
};

