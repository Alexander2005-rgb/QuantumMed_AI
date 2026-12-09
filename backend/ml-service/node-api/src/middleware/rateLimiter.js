const rateLimit = require('express-rate-limit');
const env = require('../config/env');
const { RESEARCH_DISCLAIMER } = require('../utils/constants');

const isDev = env.NODE_ENV === 'development';

const standardLimiter = rateLimit({
  windowMs: env.RATE_LIMIT_WINDOW_MS,
  max: isDev ? Math.max(env.RATE_LIMIT_MAX_REQUESTS, 1000) : env.RATE_LIMIT_MAX_REQUESTS,
  standardHeaders: true,
  legacyHeaders: false,
  // Auth endpoints have their own dedicated limiter; health checks should never be throttled
  skip: (req) => req.path.startsWith('/auth') || req.path === '/health',
  message: {
    success: false,
    error: {
      code: 'RATE_LIMIT_EXCEEDED',
      message: 'Too many requests originating from this IP address. Please retry later.',
    },
    disclaimer: RESEARCH_DISCLAIMER,
  },
});

const authLimiter = rateLimit({
  windowMs: isDev ? 5 * 60 * 1000 : 15 * 60 * 1000, // 5 min in dev, 15 min in prod
  max: isDev ? 100 : 20, // Failed attempts allowed per window
  skipSuccessfulRequests: true, // Legitimate logins do not burn brute-force quota
  standardHeaders: true,
  legacyHeaders: false,
  keyGenerator: (req) => {
    const email = typeof req.body?.email === 'string' ? req.body.email.trim().toLowerCase() : '';
    return email ? `${req.ip}:${email}` : req.ip;
  },
  message: {
    success: false,
    error: {
      code: 'AUTH_RATE_LIMIT_EXCEEDED',
      message: isDev
        ? 'Too many failed authentication attempts. Please wait a few minutes before retrying.'
        : 'Too many failed authentication attempts. Please wait 15 minutes before retrying.',
    },
    disclaimer: RESEARCH_DISCLAIMER,
  },
});

module.exports = {
  standardLimiter,
  authLimiter,
};
