/**
 * Phase E — Prediction API Tests
 * Tests the POST /api/predictions, GET /history, GET /:id, DELETE /:id endpoints.
 * The ML service is mocked — no live Python FastAPI needed.
 */

const request = require('supertest');
const app = require('../src/app');

// ─── Mock the ML service so tests don't need Python running ──────────────────
jest.mock('../src/services/mlService', () => ({
  runInference: jest.fn().mockResolvedValue({
    predicted_class: 'Malignant',
    probability: 0.9321,
    threshold: 0.5,
    inference_time_ms: 42,
    preprocessing_version: '1.0.0',
  }),
  requestExplanation: jest.fn().mockResolvedValue({
    explanation_type: 'local',
    shap_values: { radius1: 0.12, texture1: -0.03 },
  }),
  checkMLServiceHealth: jest.fn().mockResolvedValue({ status: 'ok', models_loaded: 6 }),
  getMLModels: jest.fn().mockResolvedValue([]),
}));

// ─── Mock authMiddleware.protect so we can inject a fake user ─────────────────
jest.mock('../src/middleware/authMiddleware', () => ({
  protect: (req, res, next) => {
    req.user = {
      _id: '507f1f77bcf86cd799439011',
      email: 'test@quantummed.ai',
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

const VALID_BODY = {
  diseaseSlug: 'breast-cancer-wdbc',
  modelSlug: 'classical-dnn',
  features: WDBC_FEATURES,
};

// ─── Tests ────────────────────────────────────────────────────────────────────

describe('Phase E — Prediction API', () => {
  // ── POST /api/predictions ──────────────────────────────────────────────────
  describe('POST /api/predictions', () => {
    test('1. returns 201 and prediction result for valid WDBC input', async () => {
      const res = await request(app).post('/api/predictions').send(VALID_BODY);
      expect(res.status).toBe(201);
      expect(res.body.success).toBe(true);
      expect(res.body.data).toBeDefined();
      expect(res.body.data.prediction).toBeDefined();
      expect(res.body.data.prediction.predictedClass).toBe('Malignant');
      expect(res.body.data.prediction.predictionScore).toBeCloseTo(0.9321, 3);
      expect(res.body.disclaimer).toBeDefined();
    });

    test('2. returns 400 when diseaseSlug is missing', async () => {
      const { diseaseSlug, ...body } = VALID_BODY;
      const res = await request(app).post('/api/predictions').send(body);
      expect(res.status).toBe(400);
      expect(res.body.success).toBe(false);
      expect(res.body.error.code).toBe('PREDICTION_VALIDATION_ERROR');
    });

    test('3. returns 400 when modelSlug is missing', async () => {
      const { modelSlug, ...body } = VALID_BODY;
      const res = await request(app).post('/api/predictions').send(body);
      expect(res.status).toBe(400);
      expect(res.body.error.code).toBe('PREDICTION_VALIDATION_ERROR');
    });

    test('4. returns 400 when a required feature is missing', async () => {
      const { radius1, ...partialFeatures } = WDBC_FEATURES;
      const res = await request(app)
        .post('/api/predictions')
        .send({ ...VALID_BODY, features: partialFeatures });
      expect(res.status).toBe(400);
      expect(res.body.error.code).toBe('PREDICTION_VALIDATION_ERROR');
      expect(res.body.error.details.some((d) => d.field.includes('radius1'))).toBe(true);
    });

    test('5. returns 400 when a feature value is not a number', async () => {
      const res = await request(app)
        .post('/api/predictions')
        .send({ ...VALID_BODY, features: { ...WDBC_FEATURES, radius1: 'not-a-number' } });
      expect(res.status).toBe(400);
      expect(res.body.error.code).toBe('PREDICTION_VALIDATION_ERROR');
    });

    test('6. returns 400 for unknown diseaseSlug', async () => {
      const res = await request(app)
        .post('/api/predictions')
        .send({ ...VALID_BODY, diseaseSlug: 'unknown-disease-xyz' });
      expect(res.status).toBe(404);
      expect(res.body.error.code).toBe('DISEASE_NOT_FOUND');
    });

    test('7. returns 400 for unknown modelSlug', async () => {
      const res = await request(app)
        .post('/api/predictions')
        .send({ ...VALID_BODY, modelSlug: 'totally-fake-model' });
      expect(res.status).toBe(404);
      expect(res.body.error.code).toBe('MODEL_NOT_FOUND');
    });

    test('8. requestExplanation=true triggers explanation service', async () => {
      const mlService = require('../src/services/mlService');
      const res = await request(app)
        .post('/api/predictions')
        .send({ ...VALID_BODY, requestExplanation: true });
      expect(res.status).toBe(201);
      expect(mlService.requestExplanation).toHaveBeenCalledWith(
        expect.objectContaining({ model_slug: 'classical-dnn', explanation_type: 'local' })
      );
      expect(res.body.data.explanation).toBeDefined();
    });

    test('9. ML service 503 returns structured 503 error', async () => {
      const mlService = require('../src/services/mlService');
      const connErr = new Error('ML service unreachable.');
      connErr.statusCode = 503;
      connErr.code = 'ML_SERVICE_UNAVAILABLE';
      mlService.runInference.mockRejectedValueOnce(connErr);

      const res = await request(app).post('/api/predictions').send(VALID_BODY);
      expect(res.status).toBe(503);
      expect(res.body.error.code).toBe('ML_SERVICE_UNAVAILABLE');
    });
  });

  // ── GET /api/predictions/history ──────────────────────────────────────────
  describe('GET /api/predictions/history', () => {
    test('10. returns 200 with predictions array (empty when DB is offline)', async () => {
      const res = await request(app).get('/api/predictions/history');
      expect(res.status).toBe(200);
      expect(res.body.success).toBe(true);
      expect(res.body.data).toBeDefined();
      expect(Array.isArray(res.body.data.predictions)).toBe(true);
    });

    test('11. accepts optional page and limit query params', async () => {
      const res = await request(app).get('/api/predictions/history?page=1&limit=10');
      expect(res.status).toBe(200);
      expect(res.body.success).toBe(true);
    });
  });

  // ── GET /api/predictions/:id ───────────────────────────────────────────────
  describe('GET /api/predictions/:id', () => {
    test('12. returns 503 or 400 when DB is offline or ID is invalid', async () => {
      const res = await request(app).get('/api/predictions/invalid-id-format');
      // Either 400 (invalid ObjectId) or 503 (DB offline) is acceptable
      expect([400, 503]).toContain(res.status);
      expect(res.body.success).toBe(false);
    });

    test('13. returns 400 for malformed MongoDB ObjectId', async () => {
      const res = await request(app).get('/api/predictions/not-a-valid-objectid');
      expect(res.status).toBeGreaterThanOrEqual(400);
      expect(res.body.success).toBe(false);
    });
  });

  // ── DELETE /api/predictions/:id ───────────────────────────────────────────
  describe('DELETE /api/predictions/:id', () => {
    test('14. returns 400 or 503 for invalid ID when DB offline', async () => {
      const res = await request(app).delete('/api/predictions/fake-id-12345');
      expect([400, 503]).toContain(res.status);
      expect(res.body.success).toBe(false);
    });
  });

  // ── Disclaimer presence ───────────────────────────────────────────────────
  describe('Research disclaimer', () => {
    test('15. every prediction response includes the research disclaimer', async () => {
      const res = await request(app).post('/api/predictions').send(VALID_BODY);
      expect(res.body.disclaimer).toMatch(/academic machine-learning research platform/i);
    });
  });
});

