const request = require('supertest');
const jwt = require('jsonwebtoken');
const bcrypt = require('bcryptjs');
const app = require('../src/app');
const User = require('../src/models/User');
const env = require('../src/config/env');
const { ROLES } = require('../src/utils/constants');

// Mock Mongoose User model for unit/integration testing
jest.mock('../src/models/User');

describe('Authentication and RBAC Endpoints (Phase B)', () => {
  const mockUserId = '654321654321654321654321';
  const mockUser = {
    _id: mockUserId,
    name: 'Jane Doe',
    email: 'jane.doe@clinic.org',
    role: ROLES.USER,
    institution: 'General Hospital',
    isActive: true,
    comparePassword: jest.fn(),
    save: jest.fn().mockResolvedValue(true),
    toJSON: function () {
      return {
        _id: this._id,
        name: this.name,
        email: this.email,
        role: this.role,
        institution: this.institution,
        isActive: this.isActive,
      };
    },
  };

  const validToken = jwt.sign(
    { id: mockUserId, email: mockUser.email, role: mockUser.role },
    env.JWT_SECRET,
    { expiresIn: '1h' }
  );

  beforeEach(() => {
    jest.clearAllMocks();
  });

  describe('POST /api/auth/register', () => {
    it('should reject registration if email is invalid', async () => {
      const res = await request(app)
        .post('/api/auth/register')
        .send({
          name: 'Jane Doe',
          email: 'not-an-email',
          password: 'StrongPassword123',
        });

      expect(res.statusCode).toBe(400);
      expect(res.body.success).toBe(false);
      expect(res.body.error.code).toBe('VALIDATION_ERROR');
    });

    it('should reject registration if password is weak', async () => {
      const res = await request(app)
        .post('/api/auth/register')
        .send({
          name: 'Jane Doe',
          email: 'valid@example.com',
          password: 'weak',
        });

      expect(res.statusCode).toBe(400);
      expect(res.body.success).toBe(false);
      expect(res.body.error.code).toBe('VALIDATION_ERROR');
    });

    it('should register a new user successfully with valid payload', async () => {
      User.findOne.mockResolvedValue(null);
      User.create.mockResolvedValue(mockUser);

      const res = await request(app)
        .post('/api/auth/register')
        .send({
          name: 'Jane Doe',
          email: 'jane.doe@clinic.org',
          password: 'Password123',
          role: ROLES.USER,
          institution: 'General Hospital',
        });

      expect(res.statusCode).toBe(201);
      expect(res.body.success).toBe(true);
      expect(res.body.data.token).toBeDefined();
      expect(res.body.data.user.email).toBe('jane.doe@clinic.org');
      expect(res.body.data.user.role).toBe(ROLES.USER);
      expect(res.body.disclaimer).toBeDefined();
    });

    it('should reject registration if attempting to register as researcher or admin', async () => {
      const resResearcher = await request(app)
        .post('/api/auth/register')
        .send({
          name: 'Fake Researcher',
          email: 'hacker@research.org',
          password: 'Password123',
          role: ROLES.RESEARCHER,
        });

      expect(resResearcher.statusCode).toBe(400);
      expect(resResearcher.body.success).toBe(false);
      expect(resResearcher.body.error.code).toBe('VALIDATION_ERROR');

      const resAdmin = await request(app)
        .post('/api/auth/register')
        .send({
          name: 'Fake Admin',
          email: 'hacker@admin.org',
          password: 'Password123',
          role: ROLES.ADMIN,
        });

      expect(resAdmin.statusCode).toBe(400);
      expect(resAdmin.body.success).toBe(false);
      expect(resAdmin.body.error.code).toBe('VALIDATION_ERROR');
    });

    it('should return 409 if email is already registered', async () => {
      User.findOne.mockResolvedValue(mockUser);

      const res = await request(app)
        .post('/api/auth/register')
        .send({
          name: 'Jane Doe',
          email: 'jane.doe@clinic.org',
          password: 'Password123',
        });

      expect(res.statusCode).toBe(409);
      expect(res.body.success).toBe(false);
      expect(res.body.error.code).toBe('EMAIL_ALREADY_EXISTS');
    });
  });

  describe('POST /api/auth/login', () => {
    it('should fail login when user does not exist', async () => {
      User.findOne.mockReturnValue({
        select: jest.fn().mockResolvedValue(null),
      });

      const res = await request(app)
        .post('/api/auth/login')
        .send({
          email: 'nonexistent@example.com',
          password: 'Password123',
        });

      expect(res.statusCode).toBe(401);
      expect(res.body.success).toBe(false);
      expect(res.body.error.code).toBe('INVALID_CREDENTIALS');
    });

    it('should fail login when password does not match', async () => {
      const userWithFailedAuth = {
        ...mockUser,
        comparePassword: jest.fn().mockResolvedValue(false),
      };

      User.findOne.mockReturnValue({
        select: jest.fn().mockResolvedValue(userWithFailedAuth),
      });

      const res = await request(app)
        .post('/api/auth/login')
        .send({
          email: 'jane.doe@clinic.org',
          password: 'WrongPassword123',
        });

      expect(res.statusCode).toBe(401);
      expect(res.body.success).toBe(false);
      expect(res.body.error.code).toBe('INVALID_CREDENTIALS');
    });

    it('should successfully authenticate user with valid credentials', async () => {
      const userWithSuccessAuth = {
        ...mockUser,
        comparePassword: jest.fn().mockResolvedValue(true),
      };

      User.findOne.mockReturnValue({
        select: jest.fn().mockResolvedValue(userWithSuccessAuth),
      });

      const res = await request(app)
        .post('/api/auth/login')
        .send({
          email: 'jane.doe@clinic.org',
          password: 'Password123',
        });

      expect(res.statusCode).toBe(200);
      expect(res.body.success).toBe(true);
      expect(res.body.data.token).toBeDefined();
      expect(res.body.data.user.email).toBe('jane.doe@clinic.org');
    });
  });

  describe('GET /api/auth/me', () => {
    it('should reject request without Authorization header', async () => {
      const res = await request(app).get('/api/auth/me');

      expect(res.statusCode).toBe(401);
      expect(res.body.success).toBe(false);
      expect(res.body.error.code).toBe('AUTHENTICATION_REQUIRED');
    });

    it('should reject request with invalid JWT token', async () => {
      const res = await request(app)
        .get('/api/auth/me')
        .set('Authorization', 'Bearer invalid.token.payload');

      expect(res.statusCode).toBe(401);
      expect(res.body.success).toBe(false);
      expect(res.body.error.code).toBe('INVALID_TOKEN');
    });

    it('should return profile for authenticated user', async () => {
      User.findById.mockResolvedValue(mockUser);

      const res = await request(app)
        .get('/api/auth/me')
        .set('Authorization', `Bearer ${validToken}`);

      expect(res.statusCode).toBe(200);
      expect(res.body.success).toBe(true);
      expect(res.body.data.user.email).toBe('jane.doe@clinic.org');
    });
  });
});
