const express = require('express');
const router = express.Router();
const axios = require('axios');
const asyncHandler = require('express-async-handler');
const { protect } = require('../middleware/authMiddleware');
const { cardioFeaturesSchema } = require('../validators/predictionValidators');
const { RESEARCH_DISCLAIMER } = require('../utils/constants');
const env = require('../config/env');
const logger = require('../utils/logger');

// URL for internal Python service (FastAPI runs on port 8000)
const FASTAPI_URL = env.ML_SERVICE_URL || 'http://127.0.0.1:8000';

/**
 * Forward request to Python FastAPI microservice
 */
async function forwardToFastAPI(endpoint, method = 'GET', data = null) {
  try {
    const res = await axios({
      method,
      url: `${FASTAPI_URL}${endpoint}`,
      data,
      timeout: 60000,
      headers: {
        'Content-Type': 'application/json',
      },
    });
    return res.data;
  } catch (error) {
    logger.error(`Error communicating with FastAPI endpoint ${endpoint}:`, {
      message: error.message,
      detail: error.response?.data?.detail,
    });
    const err = new Error(
      error.response?.data?.detail ||
      error.response?.data?.message ||
      'Cardiovascular Python service unavailable'
    );
    err.statusCode = error.response?.status || 502;
    throw err;
  }
}

// ─── Cardiovascular Prediction Endpoints ─────────────────────────────────────

// GET /api/cardiovascular/health
router.get(
  '/health',
  asyncHandler(async (req, res) => {
    const data = await forwardToFastAPI('/api/cardiovascular/health');
    res.status(200).json({ success: true, data, disclaimer: RESEARCH_DISCLAIMER });
  })
);

// GET /api/cardiovascular/features
router.get(
  '/features',
  asyncHandler(async (req, res) => {
    const data = await forwardToFastAPI('/api/cardiovascular/features');
    res.status(200).json({ success: true, data, disclaimer: RESEARCH_DISCLAIMER });
  })
);

// GET /api/cardiovascular/models
router.get(
  '/models',
  asyncHandler(async (req, res) => {
    const data = await forwardToFastAPI('/api/cardiovascular/models');
    res.status(200).json({ success: true, data, disclaimer: RESEARCH_DISCLAIMER });
  })
);

// GET /api/cardiovascular/metrics
router.get(
  '/metrics',
  asyncHandler(async (req, res) => {
    const data = await forwardToFastAPI('/api/cardiovascular/metrics');
    res.status(200).json({ success: true, data, disclaimer: RESEARCH_DISCLAIMER });
  })
);

// GET /api/cardiovascular/benchmarking
router.get(
  '/benchmarking',
  asyncHandler(async (req, res) => {
    const data = await forwardToFastAPI('/api/cardiovascular/benchmarking');
    res.status(200).json({ success: true, data, disclaimer: RESEARCH_DISCLAIMER });
  })
);

// POST /api/cardiovascular/predict
router.post(
  '/predict',
  asyncHandler(async (req, res) => {
    // Validate inputs using Zod
    const parsed = cardioFeaturesSchema.safeParse(req.body);
    if (!parsed.success) {
      return res.status(400).json({
        success: false,
        error: {
          code: 'VALIDATION_ERROR',
          message: 'Invalid cardiovascular biomarkers provided.',
          details: parsed.error.errors,
        },
        disclaimer: RESEARCH_DISCLAIMER,
      });
    }

    const data = await forwardToFastAPI('/api/cardiovascular/predict', 'POST', parsed.data);
    res.status(200).json({ success: true, ...data, disclaimer: RESEARCH_DISCLAIMER });
  })
);

// ─── Cardiovascular Explainability Endpoints ─────────────────────────────────

// GET /api/cardiovascular/explainability/health
router.get(
  '/explainability/health',
  asyncHandler(async (req, res) => {
    const data = await forwardToFastAPI('/api/cardiovascular/explainability/health');
    res.status(200).json({ success: true, data, disclaimer: RESEARCH_DISCLAIMER });
  })
);

// GET /api/cardiovascular/explainability/model
router.get(
  '/explainability/model',
  asyncHandler(async (req, res) => {
    const data = await forwardToFastAPI('/api/cardiovascular/explainability/model');
    res.status(200).json({ success: true, data, disclaimer: RESEARCH_DISCLAIMER });
  })
);

// GET /api/cardiovascular/explainability/features
router.get(
  '/explainability/features',
  asyncHandler(async (req, res) => {
    const data = await forwardToFastAPI('/api/cardiovascular/explainability/features');
    res.status(200).json({ success: true, data, disclaimer: RESEARCH_DISCLAIMER });
  })
);

// GET /api/cardiovascular/explainability/global
router.get(
  '/explainability/global',
  asyncHandler(async (req, res) => {
    const data = await forwardToFastAPI('/api/cardiovascular/explainability/global');
    res.status(200).json({ success: true, ...data, disclaimer: RESEARCH_DISCLAIMER });
  })
);

// POST /api/cardiovascular/explainability/local
router.post(
  '/explainability/local',
  asyncHandler(async (req, res) => {
    const rawFeatures = req.body.features || req.body;
    const parsed = cardioFeaturesSchema.safeParse(rawFeatures);
    if (!parsed.success) {
      return res.status(400).json({
        success: false,
        error: {
          code: 'VALIDATION_ERROR',
          message: 'Invalid cardiovascular biomarkers provided.',
          details: parsed.error.errors,
        },
        disclaimer: RESEARCH_DISCLAIMER,
      });
    }

    const data = await forwardToFastAPI('/api/cardiovascular/explainability/local', 'POST', {
      features: parsed.data,
      enable_cache: req.body.enable_cache || false,
    });
    res.status(200).json({ success: true, ...data, disclaimer: RESEARCH_DISCLAIMER });
  })
);

module.exports = router;
