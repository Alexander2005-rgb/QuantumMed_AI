const express = require('express');
const router = express.Router();
const rateLimit = require('express-rate-limit');

const { protect, authorize } = require('../middleware/authMiddleware');
const {
  computeLocalExplanation,
  getGlobalExplanation,
  invalidateGlobalCache,
} = require('../controllers/explanationController');
const { ROLES } = require('../utils/constants');

// ─── SHAP-specific rate limiter ───────────────────────────────────────────────
// SHAP computation is significantly more expensive than inference alone
// (runs many background predictions). Keep this strict.
const explanationLimiter = rateLimit({
  windowMs: 15 * 60 * 1000, // 15 minutes
  max: 10,                   // 10 SHAP calls per 15 min per IP
  standardHeaders: true,
  legacyHeaders: false,
  message: {
    success: false,
    error: {
      code: 'EXPLANATION_RATE_LIMIT_EXCEEDED',
      message:
        'Too many SHAP explanation requests. SHAP computation is resource-intensive; ' +
        'please wait before submitting another explanation request.',
    },
  },
  skip: (req) => {
    // Researchers and admins bypass the strict per-IP limit
    return req.user && (req.user.role === ROLES.ADMIN || req.user.role === ROLES.RESEARCHER);
  },
});

// ─── Routes ───────────────────────────────────────────────────────────────────

// POST /api/explanations
// Local per-instance SHAP explanation (all authenticated users, rate limited)
router.post('/', protect, explanationLimiter, computeLocalExplanation);

// GET /api/explanations/global/:modelSlug
// Pre-computed global importance (all authenticated users, cached 1 hr, no rate limit)
router.get('/global/:modelSlug', protect, getGlobalExplanation);

// DELETE /api/explanations/global/cache/:modelSlug
// Invalidate global explanation cache (admin only)
router.delete(
  '/global/cache/:modelSlug',
  protect,
  authorize(ROLES.ADMIN),
  invalidateGlobalCache
);

module.exports = router;

