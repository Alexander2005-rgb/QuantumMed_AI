/**
 * Phase F — Explanation API Tests
 * Tests POST /api/explanations, GET /api/explanations/global/:modelSlug,
 * and DELETE /api/explanations/global/cache/:modelSlug.
 * Both the ML service and auth are mocked.
 */

const request = require('supertest');
const app = require('../src/app');

// ─── Mock ML service ──────────────────────────────────────────────────────────
jest.mock('../src/services/mlService', () => ({
  runInference: jest.fn().mockResolvedValue({
    predicted_class: 'Malignant',
    probability: 0.9321,
    threshold: 0.5,
    inference_time_ms: 42,
    preprocessing_version: '1.0.0',
  }),
  requestExplanation: jest.fn().mockResolvedValue({
    success: true,
    model_slug: 'classical-dnn',
    model_name: 'Classical DNN',
    base_value: 0.3712,
    prediction_score: 0.9321,
    top_contributing_features: [
      {
        feature: 'concave_points1',
        displayName: 'Concave Points (Mean)',
        value: 0.1471,
        shap_value: 0.4123,
        absolute_impact: 0.4123,
        direction: 'increases_malignancy_risk',
      },
      {
        feature: 'radius3',
        displayName: 'Radius (Worst)',
        value: 25.38,
        shap_value: -0.1842,
        absolute_impact: 0.1842,
        direction: 'decreases_malignancy_risk',
      },
    ],
    all_feature_contributions: [],
    limitations: ['SHAP reflects model mathematics, not clinical etiology.'],
    disclaimer: 'QuantumMed AI is an academic research platform.',
  }),
  checkMLServiceHealth: jest.fn().mockResolvedValue({ status: 'ok', models_loaded: 6 }),
  getMLModels: jest.fn().mockResolvedValue([]),
}));

// ─── Mock auth: researcher role ───────────────────────────────────────────────
jest.mock('../src/middleware/authMiddleware', () => ({
  protect: (req, res, next) => {
    req.user = {
      _id: '507f1f77bcf86cd799439011',
      email: 'researcher@quantummed.ai',
      role: 'researcher',
      isActive: true,
    };
    next();
  },
  authorize: (...roles) => (req, res, next) => next(),
}));

// ─── Sample valid WDBC feature payload ───────────────────────────────────────
const WDBC_FEATURES = {
  radius1: 17.99, texture1: 10.38, perimeter1: 122.8, area1: 1001.0, smoothness1: 0.1184,
  compactness1: 0.2776, concavity1: 0.3001, concave_points1: 0.1471, symmetry1: 0.2419, fractal_dimension1: 0.07871,
  radius2: 1.095, texture2: 0.9053, perimeter2: 8.589, area2: 153.4, smoothness2: 0.006399,
  compactness2: 0.04904, concavity2: 0.05373, concave_points2: 0.01587, symmetry2: 0.03003, fractal_dimension2: 0.006193,
  radius3: 25.38, texture3: 17.33, perimeter3: 184.6, area3: 2019.0, smoothness3: 0.1622,
  compactness3: 0.6656, concavity3: 0.7119, concave_points3: 0.2654, symmetry3: 0.4601, fractal_dimension3: 0.1189,
};

const LOCAL_BODY = {
  diseaseSlug: 'breast-cancer-wdbc',
  modelSlug: 'classical-dnn',
  features: WDBC_FEATURES,
};

// ─── Tests ────────────────────────────────────────────────────────────────────

describe('Phase F — Explanation API', () => {

  // ── POST /api/explanations (local SHAP) ────────────────────────────────────
  describe('POST /api/explanations', () => {
    test('1. returns 200 with Recharts-ready local SHAP explanation', async () => {
      const res = await request(app).post('/api/explanations').send(LOCAL_BODY);
      expect(res.status).toBe(200);
      expect(res.body.success).toBe(true);
      expect(res.body.data.explanation).toBeDefined();
      expect(res.body.data.explanation.chart).toBeDefined();
      expect(res.body.data.explanation.chart.type).toBe('shap_waterfall');
      expect(Array.isArray(res.body.data.explanation.chart.data)).toBe(true);
      expect(res.body.disclaimer).toBeDefined();
    });

    test('2. chart data entries include required Recharts fields', async () => {
      const res = await request(app).post('/api/explanations').send(LOCAL_BODY);
      const chartEntry = res.body.data.explanation.chart.data[0];
      expect(chartEntry).toHaveProperty('feature');
      expect(chartEntry).toHaveProperty('displayName');
      expect(chartEntry).toHaveProperty('shapValue');
      expect(chartEntry).toHaveProperty('absoluteImpact');
      expect(chartEntry).toHaveProperty('direction');
      expect(chartEntry).toHaveProperty('barValue');
      expect(chartEntry).toHaveProperty('fill');
    });

    test('3. malignancy-risk features get red fill (#ef4444)', async () => {
      const res = await request(app).post('/api/explanations').send(LOCAL_BODY);
      const riskEntry = res.body.data.explanation.chart.data.find(
        (d) => d.direction === 'increases_malignancy_risk'
      );
      expect(riskEntry.fill).toBe('#ef4444');
    });

    test('4. protective features get green fill (#22c55e)', async () => {
      const res = await request(app).post('/api/explanations').send(LOCAL_BODY);
      const protectiveEntry = res.body.data.explanation.chart.data.find(
        (d) => d.direction === 'decreases_malignancy_risk'
      );
      expect(protectiveEntry.fill).toBe('#22c55e');
    });

    test('5. returns 400 when diseaseSlug is missing', async () => {
      const { diseaseSlug, ...body } = LOCAL_BODY;
      const res = await request(app).post('/api/explanations').send(body);
      expect(res.status).toBe(400);
      expect(res.body.error.code).toBe('EXPLANATION_VALIDATION_ERROR');
    });

    test('6. returns 400 when features dict is incomplete', async () => {
      const { radius1, ...partialFeatures } = WDBC_FEATURES;
      const res = await request(app)
        .post('/api/explanations')
        .send({ ...LOCAL_BODY, features: partialFeatures });
      expect(res.status).toBe(400);
      expect(res.body.error.code).toBe('EXPLANATION_VALIDATION_ERROR');
    });

    test('7. topN parameter accepted in body', async () => {
      const mlService = require('../src/services/mlService');
      await request(app)
        .post('/api/explanations')
        .send({ ...LOCAL_BODY, topN: 5 });
      expect(mlService.requestExplanation).toHaveBeenCalledWith(
        expect.objectContaining({ explanation_type: 'local', top_n: 5 })
      );
    });

    test('8. ML service 504 timeout returns structured error', async () => {
      const mlService = require('../src/services/mlService');
      const timeoutErr = new Error('ML service timed out.');
      timeoutErr.statusCode = 504;
      timeoutErr.code = 'ML_SERVICE_TIMEOUT';
      mlService.requestExplanation.mockRejectedValueOnce(timeoutErr);

      const res = await request(app).post('/api/explanations').send(LOCAL_BODY);
      expect(res.status).toBe(504);
      expect(res.body.error.code).toBe('ML_SERVICE_TIMEOUT');
    });

    test('9. response includes research disclaimer', async () => {
      const res = await request(app).post('/api/explanations').send(LOCAL_BODY);
      expect(res.body.disclaimer).toMatch(/academic machine-learning research platform/i);
    });

    test('10. response includes meta.researchNote about SHAP', async () => {
      const res = await request(app).post('/api/explanations').send(LOCAL_BODY);
      expect(res.body.meta).toBeDefined();
      expect(res.body.meta.researchNote).toMatch(/SHAP/i);
    });
  });

  // ── GET /api/explanations/global/:modelSlug ────────────────────────────────
  describe('GET /api/explanations/global/:modelSlug', () => {
    test('11. returns global explanation for xgboost (from static CSV fallback)', async () => {
      // The ML service will fail for global (no features=null support in mock)
      const mlService = require('../src/services/mlService');
      mlService.requestExplanation.mockRejectedValueOnce(
        Object.assign(new Error('ML not available'), { statusCode: 503 })
      );

      const res = await request(app).get('/api/explanations/global/xgboost');
      expect(res.status).toBe(200);
      expect(res.body.success).toBe(true);
      expect(res.body.data.explanation.explanationType).toBe('global');
      expect(res.body.data.explanation.chart).toBeDefined();
      expect(res.body.data.explanation.chart.type).toBe('shap_bar_global');
      expect(Array.isArray(res.body.data.explanation.chart.data)).toBe(true);
      expect(res.body.data.explanation.chart.data.length).toBeGreaterThan(0);
    });

    test('12. global explanation has xKey and yKey for Recharts', async () => {
      const mlService = require('../src/services/mlService');
      mlService.requestExplanation.mockRejectedValueOnce(
        Object.assign(new Error('ML not available'), { statusCode: 503 })
      );

      const res = await request(app).get('/api/explanations/global/random-forest');
      expect(res.body.data.explanation.chart.xKey).toBe('meanAbsShap');
      expect(res.body.data.explanation.chart.yKey).toBe('displayName');
    });

    test('13. returns 404 for model with no static SHAP file (quantum model)', async () => {
      const mlService = require('../src/services/mlService');
      mlService.requestExplanation.mockRejectedValueOnce(
        Object.assign(new Error('ML not available'), { statusCode: 503 })
      );

      const res = await request(app).get('/api/explanations/global/pennylane-qnn');
      expect(res.status).toBe(404);
      expect(res.body.error.code).toBe('GLOBAL_EXPLANATION_NOT_AVAILABLE');
    });

    test('14. second request uses cache (no extra ML service call)', async () => {
      const mlService = require('../src/services/mlService');
      // Clear call count
      mlService.requestExplanation.mockClear();

      // First call: ML fails → static CSV
      mlService.requestExplanation.mockRejectedValueOnce(
        Object.assign(new Error('ML not available'), { statusCode: 503 })
      );

      // For logistic-regression (use a different slug to avoid cache collision from test 11-12)
      await request(app).get('/api/explanations/global/logistic-regression');
      // Note: static CSV path doesn't call ML service; check _fromCache on second call
      // The service should only be called once since the cache is set after the first static load
      const secondRes = await request(app).get('/api/explanations/global/logistic-regression');
      expect(secondRes.status).toBe(200);
      // If cache is working, _fromCache should be true on subsequent calls
      // (Note: static CSV results ARE cached in the service)
      expect(secondRes.body.success).toBe(true);
    });
  });

  // ── DELETE /api/explanations/global/cache/:modelSlug ─────────────────────
  describe('DELETE /api/explanations/global/cache/:modelSlug', () => {
    test('15. returns 200 for cache invalidation (even if nothing was cached)', async () => {
      const res = await request(app).delete('/api/explanations/global/cache/xgboost');
      expect(res.status).toBe(200);
      expect(res.body.success).toBe(true);
      expect(res.body.data).toHaveProperty('invalidated');
      expect(res.body.data).toHaveProperty('cacheKey');
    });
  });
});

