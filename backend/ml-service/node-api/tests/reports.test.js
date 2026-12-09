/**
 * Phase G — Report & Benchmarking API Tests
 * Tests GET /api/reports/benchmarking/summary, /paired, /runs, /final-evaluation,
 * POST /api/reports/generate/:predictionId, and GET /api/reports/:id.
 */

const request = require('supertest');
const app = require('../src/app');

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

// ─── Mock predictionService for generatePredictionReport ──────────────────────
jest.mock('../src/services/predictionService', () => ({
  getPredictionById: jest.fn().mockImplementation((predictionId, userId, userRole) => {
    if (predictionId === 'not-found-id') {
      const err = new Error('Prediction record not found.');
      err.statusCode = 404;
      err.code = 'PREDICTION_NOT_FOUND';
      throw err;
    }
    return Promise.resolve({
      _id: predictionId,
      user: userId,
      diseaseSlug: 'breast-cancer-wdbc',
      diseaseName: 'Breast Cancer Diagnostic Classification',
      modelSlug: 'classical-dnn',
      modelName: 'Classical Deep Neural Network',
      modelParadigm: 'classical',
      modelVersion: '1.0.0',
      predictedClass: 'Malignant',
      predictionScore: 0.942,
      confidencePct: 94.2,
      threshold: 0.5,
      inferenceTimeMs: 38,
      hasExplanation: true,
    });
  }),
}));

describe('Phase G — Benchmarking & Report APIs', () => {
  // ── GET /api/reports/benchmarking/summary ──────────────────────────────────
  describe('GET /api/reports/benchmarking/summary', () => {
    test('1. returns 200 and summary statistics for Classical DNN and Hybrid QNN', async () => {
      const res = await request(app).get('/api/reports/benchmarking/summary');
      expect(res.status).toBe(200);
      expect(res.body.success).toBe(true);
      expect(res.body.data.models).toHaveLength(2);

      const dnn = res.body.data.models.find((m) => m.modelSlug === 'classical-dnn');
      const hybrid = res.body.data.models.find((m) => m.modelSlug === 'hybrid-cqc');

      expect(dnn).toBeDefined();
      expect(dnn.metrics.accuracy.mean).toBeCloseTo(0.981, 2);
      expect(hybrid).toBeDefined();
      expect(hybrid.metrics.accuracy.mean).toBeCloseTo(0.967, 2);
      expect(res.body.disclaimer).toBeDefined();
    });

    test('2. contains experiment configuration', async () => {
      const res = await request(app).get('/api/reports/benchmarking/summary');
      expect(res.body.data.config).toBeDefined();
      expect(res.body.data.config.seeds).toEqual([11, 22, 33, 44, 55]);
    });
  });

  // ── GET /api/reports/benchmarking/paired ────────────────────────────────────
  describe('GET /api/reports/benchmarking/paired', () => {
    test('3. returns 200 with paired t-test results and p-values', async () => {
      const res = await request(app).get('/api/reports/benchmarking/paired');
      expect(res.status).toBe(200);
      expect(res.body.success).toBe(true);
      expect(Array.isArray(res.body.data.results)).toBe(true);

      const accuracyDiff = res.body.data.results.find((r) => r.metric === 'accuracy');
      expect(accuracyDiff).toBeDefined();
      expect(accuracyDiff.pValue).toBeCloseTo(0.0326, 3);
      expect(accuracyDiff.statisticallySignificant).toBe(true);
    });
  });

  // ── GET /api/reports/benchmarking/runs ──────────────────────────────────────
  describe('GET /api/reports/benchmarking/runs', () => {
    test('4. returns 200 with all repeated seed runs', async () => {
      const res = await request(app).get('/api/reports/benchmarking/runs');
      expect(res.status).toBe(200);
      expect(res.body.success).toBe(true);
      expect(res.body.data.totalRuns).toBe(10); // 5 seeds x 2 models
      expect(res.body.data.runs[0]).toHaveProperty('seed');
      expect(res.body.data.runs[0]).toHaveProperty('best_validation_loss');
    });
  });

  // ── GET /api/reports/final-evaluation ───────────────────────────────────────
  describe('GET /api/reports/final-evaluation', () => {
    test('5. returns 200 with held-out test evaluation metrics and CIs', async () => {
      const res = await request(app).get('/api/reports/final-evaluation');
      expect(res.status).toBe(200);
      expect(res.body.success).toBe(true);
      expect(res.body.data.selected_model).toBe('Classical DNN');
      expect(res.body.data.metrics.accuracy).toBeCloseTo(0.9767, 3);
      expect(res.body.data.confidence_intervals.accuracy.lower).toBeDefined();
      expect(res.body.data.confidence_intervals.accuracy.upper).toBeDefined();
    });
  });

  // ── POST /api/reports/generate/:predictionId ────────────────────────────────
  describe('POST /api/reports/generate/:predictionId', () => {
    test('6. returns 201 and generates a structured research report for a prediction', async () => {
      const res = await request(app).post('/api/reports/generate/507f1f77bcf86cd799439012');
      expect(res.status).toBe(201);
      expect(res.body.success).toBe(true);
      expect(res.body.data.report).toBeDefined();
      expect(res.body.data.report.title).toMatch(/QuantumMed AI Research Diagnostic Summary/i);
      expect(res.body.data.report.predictionDetails.predictedClass).toBe('Malignant');
      expect(res.body.data.report.benchmarkReference).toBeDefined();
      expect(res.body.disclaimer).toBeDefined();
    });

    test('7. returns 404 if prediction does not exist', async () => {
      const res = await request(app).post('/api/reports/generate/not-found-id');
      expect(res.status).toBe(404);
      expect(res.body.error.code).toBe('PREDICTION_NOT_FOUND');
    });
  });

  // ── GET /api/reports/:id ────────────────────────────────────────────────────
  describe('GET /api/reports/:id', () => {
    test('8. returns 400 or 503 for invalid report ID or when DB is offline', async () => {
      const res = await request(app).get('/api/reports/invalid-report-id');
      expect([400, 503]).toContain(res.status);
      expect(res.body.success).toBe(false);
    });
  });

  // ── Research Disclaimer Verification ──────────────────────────────────────
  describe('Research disclaimer check', () => {
    test('9. every report endpoint includes the research disclaimer', async () => {
      const res = await request(app).get('/api/reports/final-evaluation');
      expect(res.body.disclaimer).toMatch(/academic machine-learning research platform/i);
    });
  });

  // ─── POST /api/reports/extract ──────────────────────────────────────────────
  describe('POST /api/reports/extract', () => {
    it('should return 400 if no file is provided in request', async () => {
      const res = await request(app).post('/api/reports/extract');
      expect(res.statusCode).toBe(400);
      expect(res.body.success).toBe(false);
      expect(res.body.error.code).toBe('FILE_REQUIRED');
    });

    it('should extract morphometrics and clinical metadata from uploaded report', async () => {
      const sampleReportText = `
        PATHOLOGY & CYTOLOGY EXAMINATION REPORT
        Patient: Anonymous Research Specimen
        Specimen: Left breast fine needle aspirate (FNA)
        BI-RADS: Category 4B
        Nuclear Morphometry Analysis:
        - Mean Radius: 17.99 mm
        - Mean Texture: 10.38 gray-scale
        - Mean Perimeter: 122.80 mm
        - Mean Area: 1001.0 mm2
        - Mean Smoothness: 0.1184
        - Mean Compactness: 0.2776
        - Mean Concavity: 0.3001
        - Mean Concave Points: 0.1471
        - Mean Symmetry: 0.2419
        - Mean Fractal Dimension: 0.0787
      `;

      const res = await request(app)
        .post('/api/reports/extract')
        .attach('report', Buffer.from(sampleReportText), 'biopsy_report.txt');

      expect(res.statusCode).toBe(200);
      expect(res.body.success).toBe(true);
      expect(res.body.data.detectedFormat).toBeDefined();
      expect(res.body.data.clinicalMetadata.birads).toBe('BI-RADS 4B');
      expect(res.body.data.clinicalMetadata.laterality).toBe('Left Breast');
      expect(res.body.data.extractedFeatures.radius1).toBe(17.99);
      expect(res.body.data.extractedFeatures.perimeter1).toBe(122.8);
      expect(res.body.data.checkpoints.length).toBe(30);
    });
  });

  // ─── POST /api/reports/feedback ─────────────────────────────────────────────
  describe('POST /api/reports/feedback', () => {
    it('should record user feedback on report extraction', async () => {
      const res = await request(app)
        .post('/api/reports/feedback')
        .send({
          reportFileName: 'biopsy_report.pdf',
          rating: 5,
          status: 'verified',
          clinicalNotes: 'All morphometrics validated against microscope micrometry.',
        });

      expect(res.statusCode).toBe(200);
      expect(res.body.success).toBe(true);
      expect(res.body.data.status).toBe('verified');
      expect(res.body.data.rating).toBe(5);
    });
  });
});
