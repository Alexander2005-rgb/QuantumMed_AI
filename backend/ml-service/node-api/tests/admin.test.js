const request = require('supertest');
const app = require('../src/app');
const { ROLES } = require('../src/utils/constants');

// Mock authMiddleware to simulate Admin role
jest.mock('../src/middleware/authMiddleware', () => ({
  protect: (req, res, next) => {
    req.user = {
      _id: '507f1f77bcf86cd799439012',
      email: 'admin@quantummed.ai',
      role: 'admin',
      isActive: true,
    };
    next();
  },
  authorize: (...roles) => (req, res, next) => {
    if (!roles.includes(req.user.role)) {
      return res.status(403).json({ success: false, message: 'Forbidden' });
    }
    next();
  },
}));

describe('Admin Endpoints (Phase H - Administrator Console)', () => {
  it('GET /api/admin/dashboard should return platform statistics', async () => {
    const res = await request(app).get('/api/admin/dashboard');
    expect(res.statusCode).toBe(200);
    expect(res.body.success).toBe(true);
    expect(res.body.data.totalUsers).toBeDefined();
    expect(res.body.data.activeDiseaseModules).toBeDefined();
    expect(res.body.data.deployedModels).toBeDefined();
  });

  it('GET /api/admin/users should list registered accounts', async () => {
    const res = await request(app).get('/api/admin/users');
    expect(res.statusCode).toBe(200);
    expect(res.body.success).toBe(true);
    expect(Array.isArray(res.body.data)).toBe(true);
  });

  it('PATCH /api/admin/users/:id/role should update user role', async () => {
    const res = await request(app)
      .patch('/api/admin/users/507f1f77bcf86cd799439013/role')
      .send({ role: 'researcher' });
    expect(res.statusCode).toBe(200);
    expect(res.body.success).toBe(true);
  });

  it('PATCH /api/admin/users/:id/status should toggle account status', async () => {
    const res = await request(app)
      .patch('/api/admin/users/507f1f77bcf86cd799439013/status')
      .send({ isActive: false });
    expect(res.statusCode).toBe(200);
    expect(res.body.success).toBe(true);
  });

  it('GET /api/admin/diseases should list disease modules', async () => {
    const res = await request(app).get('/api/admin/diseases');
    expect(res.statusCode).toBe(200);
    expect(res.body.success).toBe(true);
    expect(Array.isArray(res.body.data)).toBe(true);
  });

  it('GET /api/admin/models should list machine learning models', async () => {
    const res = await request(app).get('/api/admin/models');
    expect(res.statusCode).toBe(200);
    expect(res.body.success).toBe(true);
    expect(Array.isArray(res.body.data)).toBe(true);
  });

  it('PATCH /api/admin/models/:id/activate should toggle model active status', async () => {
    const res = await request(app)
      .patch('/api/admin/models/classical-dnn/activate')
      .send({ isActive: true });
    expect(res.statusCode).toBe(200);
    expect(res.body.success).toBe(true);
  });

  it('POST /api/admin/models/:id/rollback should record rollback to approved version', async () => {
    const res = await request(app)
      .post('/api/admin/models/classical-dnn/rollback')
      .send({ targetVersion: '1.0.0' });
    expect(res.statusCode).toBe(200);
    expect(res.body.success).toBe(true);
  });

  it('GET /api/admin/system/health should return backend services status', async () => {
    const res = await request(app).get('/api/admin/system/health');
    expect(res.statusCode).toBe(200);
    expect(res.body.success).toBe(true);
    expect(res.body.data.nodeApi).toBeDefined();
    expect(res.body.data.database).toBeDefined();
  });

  it('GET /api/admin/audit-logs should return recorded audit actions', async () => {
    const res = await request(app).get('/api/admin/audit-logs');
    expect(res.statusCode).toBe(200);
    expect(res.body.success).toBe(true);
    expect(Array.isArray(res.body.data)).toBe(true);
  });
});
