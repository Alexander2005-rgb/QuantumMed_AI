const bcrypt = require('bcryptjs');
const jwt = require('jsonwebtoken');
const mongoose = require('mongoose');
const User = require('../models/User');
const env = require('../config/env');
const logger = require('../utils/logger');
const { ROLES } = require('../utils/constants');

const BCRYPT_SALT_ROUNDS = 12;

// In-memory user store fallback when MongoDB is disconnected/offline
const inMemoryUsers = new Map();

// Pre-seeded accounts (Researcher & Admin)
const DEFAULT_RESEARCHER_ID = new mongoose.Types.ObjectId('507f1f77bcf86cd799439011');
const DEFAULT_ADMIN_ID = new mongoose.Types.ObjectId('507f1f77bcf86cd799439012');

// Pre-populate in-memory users for immediate testing & offline resilience
(async function initPreconfiguredAccounts() {
  try {
    const researcherHash = await bcrypt.hash('Researcher2026!', BCRYPT_SALT_ROUNDS);
    const adminHash = await bcrypt.hash('Admin2026!', BCRYPT_SALT_ROUNDS);

    const defaultResearcher = {
      _id: DEFAULT_RESEARCHER_ID,
      name: 'Dr. Sarah Chen (Lead Researcher)',
      email: 'researcher@quantummed.ai',
      passwordHash: researcherHash,
      role: ROLES.RESEARCHER,
      institution: 'Quantum Medical Intelligence Laboratory',
      gender: 'female',
      isActive: true,
      createdAt: new Date(),
      comparePassword: async function (candidatePassword) {
        return bcrypt.compare(candidatePassword, this.passwordHash);
      },
      toJSON: function () {
        return {
          _id: this._id,
          name: this.name,
          email: this.email,
          role: this.role,
          institution: this.institution,
          gender: this.gender,
          isActive: this.isActive,
        };
      },
    };

    const defaultAdmin = {
      _id: DEFAULT_ADMIN_ID,
      name: 'QuantumMed Administrator',
      email: 'admin@quantummed.ai',
      passwordHash: adminHash,
      role: ROLES.ADMIN,
      institution: 'QuantumMed AI Core Engineering',
      gender: 'male',
      isActive: true,
      createdAt: new Date(),
      comparePassword: async function (candidatePassword) {
        return bcrypt.compare(candidatePassword, this.passwordHash);
      },
      toJSON: function () {
        return {
          _id: this._id,
          name: this.name,
          email: this.email,
          role: this.role,
          institution: this.institution,
          gender: this.gender,
          isActive: this.isActive,
        };
      },
    };

    inMemoryUsers.set(defaultResearcher.email, defaultResearcher);
    inMemoryUsers.set(defaultResearcher._id.toString(), defaultResearcher);
    inMemoryUsers.set(defaultAdmin.email, defaultAdmin);
    inMemoryUsers.set(defaultAdmin._id.toString(), defaultAdmin);
  } catch (err) {
    logger.error('Failed to init preconfigured accounts:', { message: err.message });
  }
})();

/**
 * Generate signed JSON Web Token for authenticated user session
 */
function generateToken(user) {
  return jwt.sign(
    {
      id: user._id.toString(),
      role: user.role,
      email: user.email,
    },
    env.JWT_SECRET,
    {
      expiresIn: env.JWT_EXPIRES_IN,
    }
  );
}

/**
 * Register a new user on the QuantumMed AI platform.
 * Enforces that public self-registration is strictly for regular USER role.
 * Researcher and Admin roles are pre-configured and cannot be registered.
 */
async function registerUser({ name, email, password, role, institution, gender }) {
  if (role && role !== ROLES.USER) {
    const error = new Error('Self-registration is restricted to the user role only. Researcher and Admin accounts are pre-configured.');
    error.statusCode = 403;
    error.code = 'FORBIDDEN_ROLE_REGISTRATION';
    throw error;
  }

  const assignedRole = ROLES.USER;
  const normalizedGender = ['male', 'female', 'other'].includes(gender) ? gender : 'male';
  const normalizedEmail = email.toLowerCase().trim();
  const isDbAvailable = mongoose.connection.readyState === 1 || env.NODE_ENV === 'test';

  // If MongoDB is connected or in test suite, use Mongoose model
  if (isDbAvailable) {
    const existingUser = await User.findOne({ email: normalizedEmail });
    if (existingUser) {
      const error = new Error('An account with this email address is already registered.');
      error.statusCode = 409;
      error.code = 'EMAIL_ALREADY_EXISTS';
      throw error;
    }

    const salt = await bcrypt.genSalt(BCRYPT_SALT_ROUNDS);
    const passwordHash = await bcrypt.hash(password, salt);

    const user = await User.create({
      name,
      email: normalizedEmail,
      passwordHash,
      role: assignedRole,
      institution: institution || '',
      gender: normalizedGender,
    });

    logger.info(`New user registered successfully in MongoDB: [ID: ${user._id}] [Role: ${user.role}]`);
    const token = generateToken(user);
    return { user, token, storageMode: 'mongodb' };
  }

  // Fallback: In-memory store when MongoDB is offline / unwhitelisted in development
  logger.warn('MongoDB offline: registering user in temporary in-memory store.');
  if (inMemoryUsers.has(normalizedEmail)) {
    const error = new Error('An account with this email address is already registered.');
    error.statusCode = 409;
    error.code = 'EMAIL_ALREADY_EXISTS';
    throw error;
  }

  const salt = await bcrypt.genSalt(BCRYPT_SALT_ROUNDS);
  const passwordHash = await bcrypt.hash(password, salt);
  const fakeId = new mongoose.Types.ObjectId();

  const user = {
    _id: fakeId,
    name,
    email: normalizedEmail,
    passwordHash,
    role: assignedRole,
    institution: institution || '',
    gender: normalizedGender,
    isActive: true,
    createdAt: new Date(),
    comparePassword: async function (candidatePassword) {
      return bcrypt.compare(candidatePassword, this.passwordHash);
    },
    toJSON: function () {
      return {
        _id: this._id,
        name: this.name,
        email: this.email,
        role: this.role,
        institution: this.institution,
        gender: this.gender,
        isActive: this.isActive,
      };
    },
  };

  inMemoryUsers.set(normalizedEmail, user);
  inMemoryUsers.set(fakeId.toString(), user);

  logger.info(`New user registered in-memory: [ID: ${user._id}] [Email: ${normalizedEmail}] [Role: ${user.role}]`);
  const token = generateToken(user);
  return { user, token, storageMode: 'in-memory' };
}

/**
 * Authenticate user with email and password
 */
async function loginUser({ email, password }) {
  const normalizedEmail = email.toLowerCase().trim();
  const isDbAvailable = mongoose.connection.readyState === 1 || env.NODE_ENV === 'test';

  if (isDbAvailable) {
    const user = await User.findOne({ email: normalizedEmail }).select('+passwordHash');

    if (!user || !user.isActive) {
      // Check in-memory fallback for pre-seeded accounts if not in DB yet
      const memUser = inMemoryUsers.get(normalizedEmail);
      if (memUser && memUser.isActive) {
        const isValid = await memUser.comparePassword(password);
        if (isValid) {
          logger.info(`Pre-configured account authenticated (in-memory): [Role: ${memUser.role}]`);
          const token = generateToken(memUser);
          return { user: memUser, token };
        }
      }

      const error = new Error('Invalid email address or password.');
      error.statusCode = 401;
      error.code = 'INVALID_CREDENTIALS';
      throw error;
    }

    const isPasswordValid = await user.comparePassword(password);
    if (!isPasswordValid) {
      const error = new Error('Invalid email address or password.');
      error.statusCode = 401;
      error.code = 'INVALID_CREDENTIALS';
      throw error;
    }

    user.lastLoginAt = new Date();
    await user.save();

    logger.info(`User logged in successfully (MongoDB): [ID: ${user._id}] [Role: ${user.role}]`);
    const token = generateToken(user);
    return { user, token };
  }

  // In-memory fallback
  const memUser = inMemoryUsers.get(normalizedEmail);
  if (!memUser || !memUser.isActive) {
    const error = new Error('Invalid email address or password.');
    error.statusCode = 401;
    error.code = 'INVALID_CREDENTIALS';
    throw error;
  }

  const isValid = await memUser.comparePassword(password);
  if (!isValid) {
    const error = new Error('Invalid email address or password.');
    error.statusCode = 401;
    error.code = 'INVALID_CREDENTIALS';
    throw error;
  }

  logger.info(`User logged in successfully (in-memory): [ID: ${memUser._id}] [Role: ${memUser.role}]`);
  const token = generateToken(memUser);
  return { user: memUser, token };
}

/**
 * Retrieve user profile by user ID
 */
async function getUserProfile(userId) {
  const isDbAvailable = mongoose.connection.readyState === 1 || env.NODE_ENV === 'test';

  if (isDbAvailable) {
    const user = await User.findById(userId);
    if (!user) {
      // Fallback check in-memory
      const memUser = inMemoryUsers.get(userId.toString());
      if (memUser) return memUser;

      const error = new Error('User profile not found.');
      error.statusCode = 404;
      error.code = 'USER_NOT_FOUND';
      throw error;
    }
    return user;
  }

  // In-memory lookup
  const memUser = inMemoryUsers.get(userId.toString());
  if (!memUser) {
    const error = new Error('User profile not found.');
    error.statusCode = 404;
    error.code = 'USER_NOT_FOUND';
    throw error;
  }
  return memUser;
}

/**
 * Update user profile details
 */
async function updateUserProfile(userId, updateData) {
  const allowedUpdates = {};
  if (updateData.name !== undefined) allowedUpdates.name = updateData.name;
  if (updateData.institution !== undefined) allowedUpdates.institution = updateData.institution;

  const isDbAvailable = mongoose.connection.readyState === 1 || env.NODE_ENV === 'test';

  if (isDbAvailable) {
    const user = await User.findByIdAndUpdate(
      userId,
      { $set: allowedUpdates },
      { new: true, runValidators: true }
    );

    if (!user) {
      const error = new Error('User profile not found for update.');
      error.statusCode = 404;
      error.code = 'USER_NOT_FOUND';
      throw error;
    }

    logger.info(`User profile updated (MongoDB): [ID: ${user._id}]`);
    return user;
  }

  // In-memory update
  const memUser = inMemoryUsers.get(userId.toString());
  if (!memUser) {
    const error = new Error('User profile not found for update.');
    error.statusCode = 404;
    error.code = 'USER_NOT_FOUND';
    throw error;
  }

  if (allowedUpdates.name) memUser.name = allowedUpdates.name;
  if (allowedUpdates.institution) memUser.institution = allowedUpdates.institution;

  logger.info(`User profile updated (in-memory): [ID: ${memUser._id}]`);
  return memUser;
}

module.exports = {
  registerUser,
  loginUser,
  getUserProfile,
  updateUserProfile,
};
