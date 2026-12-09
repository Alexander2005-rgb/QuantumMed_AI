const express = require('express');
const router = express.Router();
const rateLimit = require('express-rate-limit');

const { protect, authorize } = require('../middleware/authMiddleware');
const {
  submitPrediction,
  getPredictionHistory,
  getPredictionById,
  deletePrediction,
  deleteAllHistory,
} = require('../controllers/predictionController');
const { ROLES } = require('../utils/constants');

// ─── Prediction-specific rate limiter ─────────────────────────────────────────
// Stricter than the global limiter — inference (esp. quantum) is expensive
const predictionLimiter = rateLimit({
  windowMs: 15 * 60 * 1000, // 15 minutes
  max: 20,                   // 20 inference calls per 15 min per IP
  standardHeaders: true,
  legacyHeaders: false,
  message: {
    success: false,
    error: {
      code: 'PREDICTION_RATE_LIMIT_EXCEEDED',
      message:
        'Too many prediction requests from this IP. Inference capacity is shared; ' +
        'please wait before submitting another request.',
    },
  },
  skip: (req) => {
    // Admins and researchers bypass the per-IP limit
    return req.user && (req.user.role === ROLES.ADMIN || req.user.role === ROLES.RESEARCHER);
  },
});

// ─── Routes ───────────────────────────────────────────────────────────────────

// POST /api/predictions  — Submit a prediction (all authenticated users)
router.post('/', protect, predictionLimiter, submitPrediction);

// GET /api/predictions/history  — Must be BEFORE /:id to avoid route conflict
router.get('/history', protect, getPredictionHistory);

// DELETE /api/predictions/history  — Delete ALL history for the authenticated user
router.delete('/history', protect, deleteAllHistory);

// GET /api/predictions/:id  — Retrieve a single prediction (owner or admin)
router.get('/:id', protect, getPredictionById);

// DELETE /api/predictions/:id  — Delete a prediction (owner or admin)
router.delete('/:id', protect, deletePrediction);

module.exports = router;

