const request = require('supertest');
const app = require('../src/app');

describe('Disease and Model Registry Endpoints (Phase C)', () => {
  describe('GET /api/diseases', () => {
    it('should return all available disease modules with research disclaimer', async () => {
      const res = await request(app).get('/api/diseases');

      expect(res.statusCode).toBe(200);
      expect(res.body.success).toBe(true);
      expect(Array.isArray(res.body.data)).toBe(true);
      expect(res.body.data.length).toBeGreaterThanOrEqual(3);
      expect(res.body.disclaimer).toBeDefined();

      const slugs = res.body.data.map((d) => d.slug);
      expect(slugs).toContain('breast-cancer-wdbc');
      expect(slugs).toContain('heart-disease');
      expect(slugs).toContain('diabetes-risk');
    });

    it('should filter disease modules by status', async () => {
      const res = await request(app).get('/api/diseases?status=coming_soon');

      expect(res.statusCode).toBe(200);
      expect(res.body.success).toBe(true);
      expect(res.body.data.every((d) => d.status === 'coming_soon')).toBe(true);
    });
  });

  describe('GET /api/diseases/:id', () => {
    it('should return WDBC disease details with all 30 features and quantum reduction', async () => {
      const res = await request(app).get('/api/diseases/breast-cancer-wdbc');

      expect(res.statusCode).toBe(200);
      expect(res.body.success).toBe(true);
      expect(res.body.data.slug).toBe('breast-cancer-wdbc');
      expect(res.body.data.requiredFeatures).toHaveLength(30);
      expect(res.body.data.quantumReduction.targetQubits).toBe(4);
      expect(res.body.data.quantumReduction.explainedVarianceRatio).toHaveLength(4);
    });

    it('should return 404 for unknown disease slug', async () => {
      const res = await request(app).get('/api/diseases/unknown-condition-xyz');

      expect(res.statusCode).toBe(404);
      expect(res.body.success).toBe(false);
      expect(res.body.error.code).toBe('DISEASE_NOT_FOUND');
    });
  });

  describe('GET /api/models', () => {
    it('should return all registered models across all paradigms', async () => {
      const res = await request(app).get('/api/models');

      expect(res.statusCode).toBe(200);
      expect(res.body.success).toBe(true);
      expect(Array.isArray(res.body.data)).toBe(true);
      expect(res.body.data.length).toBeGreaterThanOrEqual(9);

      const slugs = res.body.data.map((m) => m.slug);
      expect(slugs).toContain('classical-dnn');
      expect(slugs).toContain('hybrid-cqc');
      expect(slugs).toContain('pennylane-qnn');
      expect(slugs).toContain('qsvm');
      expect(slugs).toContain('vqc');
      expect(slugs).toContain('logistic-regression');
    });

    it('should filter models by quantum paradigm', async () => {
      const res = await request(app).get('/api/models?modelType=quantum');

      expect(res.statusCode).toBe(200);
      expect(res.body.success).toBe(true);
      expect(res.body.data.every((m) => m.modelType === 'quantum')).toBe(true);
      const quantumSlugs = res.body.data.map((m) => m.slug);
      expect(quantumSlugs).toContain('qsvm');
      expect(quantumSlugs).toContain('vqc');
      expect(quantumSlugs).toContain('pennylane-qnn');
    });
  });

  describe('GET /api/models/:id', () => {
    it('should return detailed metadata and metrics for selected Classical DNN', async () => {
      const res = await request(app).get('/api/models/classical-dnn');

      expect(res.statusCode).toBe(200);
      expect(res.body.success).toBe(true);
      expect(res.body.data.slug).toBe('classical-dnn');
      expect(res.body.data.checkpointIdentifier).toBe('selected_model.pth');
      expect(res.body.data.isDefault).toBe(true);
      expect(res.body.data.metrics.accuracy).toBeGreaterThan(0.95);
      expect(res.body.data.metrics.roc_auc).toBe(1.0);
    });

    it('should return 404 for nonexistent model identifier', async () => {
      const res = await request(app).get('/api/models/nonexistent-model');

      expect(res.statusCode).toBe(404);
      expect(res.body.success).toBe(false);
      expect(res.body.error.code).toBe('MODEL_NOT_FOUND');
    });
  });

  describe('GET /api/models/compare', () => {
    it('should return side-by-side benchmark comparison for WDBC', async () => {
      const res = await request(app).get('/api/models/compare?diseaseSlug=breast-cancer-wdbc');

      expect(res.statusCode).toBe(200);
      expect(res.body.success).toBe(true);
      expect(res.body.data.diseaseSlug).toBe('breast-cancer-wdbc');
      expect(res.body.data.comparison.classical.length).toBeGreaterThanOrEqual(4);
      expect(res.body.data.comparison.quantum.length).toBeGreaterThanOrEqual(3);
      expect(res.body.data.comparison.hybrid.length).toBeGreaterThanOrEqual(1);
      expect(res.body.data.paradigmSummary.classical).toBeDefined();
      expect(res.body.data.paradigmSummary.quantum).toBeDefined();
      expect(res.body.data.paradigmSummary.hybrid).toBeDefined();
      expect(res.body.data.selectedModel.slug).toBe('classical-dnn');
    });
  });
});

