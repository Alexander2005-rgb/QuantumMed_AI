const NodeCache = require('node-cache');
const mlService = require('./mlService');
const logger = require('../utils/logger');

// ─── In-Process Cache ─────────────────────────────────────────────────────────
// Global explanations are expensive; cache for 1 hour (3600 s).
// Local explanations are per-instance and NOT cached (each is unique).
const globalExplanationCache = new NodeCache({ stdTTL: 3600, checkperiod: 300 });

// ─── Helpers ──────────────────────────────────────────────────────────────────

/**
 * Build a Recharts-ready payload from a raw SHAP explanation response.
 * Both positive (risk-increasing) and negative (risk-decreasing) contributions
 * are structured identically so the frontend only needs one chart component.
 *
 * @param {object} rawExplanation  - Response from FastAPI /internal/explain
 * @returns {object}               - Recharts-ready explanation payload
 */
function buildRechartsPayload(rawExplanation) {
  const {
    model_slug,
    model_name,
    base_value,
    prediction_score,
    top_contributing_features = [],
    all_feature_contributions = [],
    limitations = [],
    disclaimer,
  } = rawExplanation;

  // Recharts waterfall/bar chart data — sorted by absolute impact descending
  const waterfallData = top_contributing_features.map((f) => ({
    feature: f.feature,
    displayName: f.displayName,
    value: f.value,
    shapValue: f.shap_value,
    absoluteImpact: f.absolute_impact,
    direction: f.direction,
    // Recharts needs a positive "fill" value and a direction indicator
    barValue: f.absolute_impact,
    fill: f.direction === 'increases_malignancy_risk' ? '#ef4444' : '#22c55e',
  }));

  // Full contributions for detailed table view
  const contributionsTable = all_feature_contributions.map((f) => ({
    feature: f.feature,
    displayName: f.displayName,
    value: f.value,
    shapValue: f.shap_value,
    absoluteImpact: f.absolute_impact,
    direction: f.direction,
  }));

  return {
    modelSlug: model_slug,
    modelName: model_name,
    baseValue: base_value,
    predictionScore: prediction_score,
    explanationType: 'local',
    chart: {
      type: 'shap_waterfall',
      xKey: 'shapValue',
      yKey: 'displayName',
      data: waterfallData,
    },
    contributionsTable,
    limitations,
    disclaimer,
    generatedAt: new Date().toISOString(),
  };
}

// ─── Service Functions ────────────────────────────────────────────────────────

/**
 * Compute a local (per-instance) SHAP explanation for a single prediction.
 * Not cached — each request uses different feature values.
 *
 * @param {object} params
 * @param {string} params.modelSlug
 * @param {string} params.diseaseSlug
 * @param {object} params.features      - 30 WDBC feature key→value dict
 * @param {number} [params.topN=10]     - How many top features to return
 * @returns {Promise<object>} Recharts-ready SHAP explanation
 */
async function computeLocalExplanation({ modelSlug, diseaseSlug, features, topN = 10 }) {
  logger.info(`Local SHAP explanation: model=${modelSlug} disease=${diseaseSlug} topN=${topN}`);

  const rawExplanation = await mlService.requestExplanation({
    model_slug: modelSlug,
    disease_slug: diseaseSlug,
    features,
    explanation_type: 'local',
    top_n: topN,
  });

  return buildRechartsPayload(rawExplanation);
}

/**
 * Retrieve pre-computed global SHAP feature importance for a model.
 * Result is cached in-process for 1 hour to avoid repeated expensive calls.
 * Falls back to static research CSV data when the ML service is unavailable.
 *
 * @param {string} modelSlug
 * @param {string} [diseaseSlug='breast-cancer-wdbc']
 * @returns {Promise<object>} Global importance payload (Recharts-ready)
 */
async function getGlobalExplanation(modelSlug, diseaseSlug = 'breast-cancer-wdbc') {
  const cacheKey = `global:${diseaseSlug}:${modelSlug}`;

  // Check cache first
  const cached = globalExplanationCache.get(cacheKey);
  if (cached) {
    logger.info(`Global explanation cache HIT: ${cacheKey}`);
    return { ...cached, _fromCache: true };
  }

  logger.info(`Global explanation cache MISS: ${cacheKey} — requesting from ML service`);

  try {
    // The ML service global endpoint returns pre-computed importance from training
    const rawGlobal = await mlService.requestExplanation({
      model_slug: modelSlug,
      disease_slug: diseaseSlug,
      features: null,          // null = global mode (no instance features)
      explanation_type: 'global',
    });

    const payload = buildGlobalPayload(modelSlug, rawGlobal);
    globalExplanationCache.set(cacheKey, payload);
    return payload;
  } catch (err) {
    logger.warn(
      `ML service unavailable for global SHAP (${modelSlug}) — serving static research data.`,
      { error: err.message }
    );
    // Serve static research file fallback and cache it
    const staticPayload = loadStaticGlobalImportance(modelSlug);
    globalExplanationCache.set(cacheKey, staticPayload);
    return staticPayload;
  }
}

/**
 * Build a Recharts-ready payload from a global SHAP response.
 */
function buildGlobalPayload(modelSlug, rawGlobal) {
  const features = (rawGlobal.global_importance || rawGlobal.top_contributing_features || []).map((f) => ({
    feature: f.feature || f.name,
    displayName: f.displayName || f.display_name || f.feature || f.name,
    meanAbsShap: f.mean_abs_shap ?? f.absoluteImpact ?? f.absolute_impact ?? 0,
    rank: f.rank ?? null,
  }));

  return {
    modelSlug,
    explanationType: 'global',
    chart: {
      type: 'shap_bar_global',
      xKey: 'meanAbsShap',
      yKey: 'displayName',
      data: features.slice(0, 15), // Top-15 for chart
    },
    allFeatures: features,
    generatedAt: new Date().toISOString(),
    disclaimer: rawGlobal.disclaimer || null,
  };
}

/**
 * Load pre-computed global SHAP feature importance from research CSV files.
 * Used as fallback when the ML service is not running.
 * Supported model slugs: logistic-regression, svm, random-forest, xgboost.
 */
function loadStaticGlobalImportance(modelSlug) {
  const path = require('path');
  const fs = require('fs');

  // Map slug → CSV file name inside research/results/classical/shap/
  const slugToFile = {
    'logistic-regression': 'logistic_regression_importance.csv',
    'svm': 'svm_importance.csv',
    'random-forest': 'random_forest_importance.csv',
    'xgboost': 'xgboost_importance.csv',
  };

  const csvName = slugToFile[modelSlug];

  if (!csvName) {
    const err = new Error(
      `Global SHAP explanation is not available for model '${modelSlug}'. ` +
        'Pre-computed importance is only available for classical sklearn models. ' +
        'Start the Python ML service to compute SHAP for deep/quantum models.'
    );
    err.statusCode = 404;
    err.code = 'GLOBAL_EXPLANATION_NOT_AVAILABLE';
    throw err;
  }

  // Resolve path relative to the QuantumMed-AI root
  // node-api is at: backend/node-api/src/services/explanationService.js
  // research is at: research/results/classical/shap/<csvName>
  const csvPath = path.resolve(
    __dirname,
    '..', '..', '..', '..', // → QuantumMed-AI root
    'research', 'results', 'classical', 'shap', csvName
  );

  if (!fs.existsSync(csvPath)) {
    const err = new Error(
      `Static SHAP importance file not found for '${modelSlug}'. ` +
        `Expected: research/results/classical/shap/${csvName}`
    );
    err.statusCode = 404;
    err.code = 'GLOBAL_EXPLANATION_FILE_MISSING';
    throw err;
  }

  // Parse CSV: expected columns — feature, mean_abs_shap (or importance)
  const raw = fs.readFileSync(csvPath, 'utf-8');
  const lines = raw.trim().split('\n');
  const headers = lines[0].split(',').map((h) => h.trim().toLowerCase().replace(/"/g, ''));

  const featureIdx = headers.indexOf('feature');
  const shapIdx = headers.findIndex((h) => h.includes('shap') || h.includes('importance') || h.includes('mean'));

  if (featureIdx === -1 || shapIdx === -1) {
    const err = new Error(`Cannot parse SHAP CSV for '${modelSlug}'. ` +
      `Headers found: ${headers.join(', ')} — expected 'feature' and a SHAP/importance column.`);
    err.statusCode = 500;
    err.code = 'SHAP_CSV_PARSE_ERROR';
    throw err;
  }

  const features = lines
    .slice(1)
    .filter((l) => l.trim().length > 0)
    .map((line, idx) => {
      const cols = line.split(',').map((c) => c.trim().replace(/"/g, ''));
      const feat = cols[featureIdx] || `feature_${idx}`;
      const val = parseFloat(cols[shapIdx]) || 0;
      return {
        feature: feat,
        displayName: feat
          .replace(/1$/, ' (Mean)')
          .replace(/2$/, ' (SE)')
          .replace(/3$/, ' (Worst)')
          .replace(/_/g, ' '),
        meanAbsShap: val,
        rank: idx + 1,
      };
    })
    .sort((a, b) => b.meanAbsShap - a.meanAbsShap);

  return {
    modelSlug,
    explanationType: 'global',
    source: 'static_research_csv',
    chart: {
      type: 'shap_bar_global',
      xKey: 'meanAbsShap',
      yKey: 'displayName',
      data: features.slice(0, 15),
    },
    allFeatures: features,
    generatedAt: new Date().toISOString(),
    disclaimer:
      'Pre-computed from research training pipeline. ' +
      'Start the Python ML service for real-time dynamic SHAP computation.',
  };
}

/**
 * Invalidate the global explanation cache for a specific model/disease.
 * Called by admin if models are updated.
 */
function invalidateGlobalCache(modelSlug, diseaseSlug = 'breast-cancer-wdbc') {
  const cacheKey = `global:${diseaseSlug}:${modelSlug}`;
  const deleted = globalExplanationCache.del(cacheKey);
  logger.info(`Global SHAP cache invalidated: ${cacheKey} (deleted=${deleted})`);
  return { invalidated: deleted > 0, cacheKey };
}

module.exports = {
  computeLocalExplanation,
  getGlobalExplanation,
  invalidateGlobalCache,
};

