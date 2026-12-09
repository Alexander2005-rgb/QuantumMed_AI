const jwt = require('jsonwebtoken');
const mongoose = require('mongoose');
const User = require('../models/User');
const env = require('../config/env');
const { ROLES, RESEARCH_DISCLAIMER } = require('../utils/constants');

/**
 * Protect routes: Validates incoming JWT Bearer token and binds authenticated user
 */
async function protect(req, res, next) {
  let token;

  if (
    req.headers.authorization &&
    req.headers.authorization.startsWith('Bearer ')
  ) {
    token = req.headers.authorization.split(' ')[1];
  }

  if (!token) {
    return res.status(401).json({
      success: false,
      error: {
        code: 'AUTHENTICATION_REQUIRED',
        message: 'Access denied. Bearer token missing in Authorization header.',
      },
      disclaimer: RESEARCH_DISCLAIMER,
    });
  }

  try {
    const decoded = jwt.verify(token, env.JWT_SECRET);

    let user = null;
    const isDbAvailable = mongoose.connection.readyState === 1 || env.NODE_ENV === 'test';
    if (isDbAvailable) {
      user = await User.findById(decoded.id);
    } else {
      // In-memory fallback
      const authService = require('../services/authService');
      try {
        user = await authService.getUserProfile(decoded.id);
      } catch {
        user = null;
      }
    }

    if (!user) {
      return res.status(401).json({
        success: false,
        error: {
          code: 'USER_NOT_FOUND',
          message: 'The user belonging to this token no longer exists.',
        },
        disclaimer: RESEARCH_DISCLAIMER,
      });
    }

    if (!user.isActive) {
      return res.status(403).json({
        success: false,
        error: {
          code: 'ACCOUNT_DEACTIVATED',
          message: 'This account has been deactivated. Please contact an administrator.',
        },
        disclaimer: RESEARCH_DISCLAIMER,
      });
    }

    req.user = user;
    next();
  } catch (error) {
    let errorCode = 'INVALID_TOKEN';
    let message = 'Invalid authentication token provided.';

    if (error.name === 'TokenExpiredError') {
      errorCode = 'TOKEN_EXPIRED';
      message = 'Your session token has expired. Please log in again.';
    }

    return res.status(401).json({
      success: false,
      error: {
        code: errorCode,
        message,
      },
      disclaimer: RESEARCH_DISCLAIMER,
    });
  }
}

/**
 * Authorize access to specific system roles (Admin, Researcher, User)
 * @param  {...string} roles - Allowed system roles
 */
function authorize(...roles) {
  return (req, res, next) => {
    if (!req.user) {
      return res.status(401).json({
        success: false,
        error: {
          code: 'AUTHENTICATION_REQUIRED',
          message: 'Authentication required prior to role verification.',
        },
        disclaimer: RESEARCH_DISCLAIMER,
      });
    }

    if (!roles.includes(req.user.role)) {
      return res.status(403).json({
        success: false,
        error: {
          code: 'FORBIDDEN_INSUFFICIENT_PERMISSIONS',
          message: `Forbidden: Role '${req.user.role}' lacks permission to perform this action. Required: [${roles.join(', ')}].`,
        },
        disclaimer: RESEARCH_DISCLAIMER,
      });
    }

    next();
  };
}

module.exports = {
  protect,
  authorize,
};

