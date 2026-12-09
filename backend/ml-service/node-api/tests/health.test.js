const request = require('supertest');
const app = require('../src/app');

describe('Health and Metadata Endpoints', () => {
  it('GET /api should return API metadata and research disclaimer', async () => {
    const res = await request(app).get('/api');
    expect(res.statusCode).toBe(200);
    expect(res.body.success).toBe(true);
    expect(res.body.name).toContain('QuantumMed AI');
    expect(res.body.disclaimer).toBeDefined();
    expect(res.headers['x-research-platform']).toBe('QuantumMed-AI-Research-Only');
  });

  it('GET /api/health should return system status structure', async () => {
    const res = await request(app).get('/api/health');
    expect([200, 503]).toContain(res.statusCode);
    expect(res.body.service).toBe('QuantumMed-AI Node API');
    expect(res.body.database).toBeDefined();
    expect(res.body.database.state).toBeDefined();
    expect(res.body.system).toBeDefined();
    expect(res.body.disclaimer).toBeDefined();
  });

  it('GET /api/nonexistent-route should return structured 404', async () => {
    const res = await request(app).get('/api/nonexistent-route');
    expect(res.statusCode).toBe(404);
    expect(res.body.success).toBe(false);
    expect(res.body.error.code).toBe('ROUTE_NOT_FOUND');
    expect(res.body.disclaimer).toBeDefined();
  });
});

