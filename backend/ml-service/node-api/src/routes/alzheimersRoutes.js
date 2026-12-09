const express = require('express');
const router = express.Router();
const axios = require('axios');
const asyncHandler = require('express-async-handler');
const jwt = require('jsonwebtoken');
const mongoose = require('mongoose');
const Prediction = require('../models/Prediction');
const User = require('../models/User');
const { RESEARCH_DISCLAIMER } = require('../utils/constants');
const env = require('../config/env');
const logger = require('../utils/logger');

const FASTAPI_URL = env.ML_SERVICE_URL || 'http://127.0.0.1:8000';

async function forwardToFastAPI(endpoint, method = 'GET', data = null, params = null) {
  try {
    const res = await axios({
      method,
      url: `${FASTAPI_URL}${endpoint}`,
      data,
      params,
      timeout: 60000,
      headers: {
        'Content-Type': 'application/json',
      },
    });
    return res.data;
  } catch (error) {
    logger.error(`Error communicating with Alzheimer's FastAPI endpoint ${endpoint}:`, {
      message: error.message,
      status: error.response?.status,
    });
    const err = new Error(
      error.response?.data?.detail ||
      error.response?.data?.message ||
      "Alzheimer's Python service unavailable"
    );
    err.statusCode = error.response?.status || 502;
    throw err;
  }
}

async function resolveOptionalUser(req) {
  try {
    const authHeader = req.headers.authorization;
    if (!authHeader || !authHeader.startsWith('Bearer ')) return null;
    const token = authHeader.split(' ')[1];
    const decoded = jwt.verify(token, env.JWT_SECRET);
    if (mongoose.connection.readyState === 1 && decoded?.id) {
      return await User.findById(decoded.id).select('_id role');
    }
    return decoded?.id ? { _id: decoded.id } : null;
  } catch {
    return null;
  }
}

router.get('/health', asyncHandler(async (req, res) => {
  const data = await forwardToFastAPI('/api/alzheimers/health');
  res.status(200).json({ success: true, data, disclaimer: RESEARCH_DISCLAIMER });
}));

router.get('/configurations', asyncHandler(async (req, res) => {
  const data = await forwardToFastAPI('/api/alzheimers/configurations');
  res.status(200).json({ success: true, data, disclaimer: RESEARCH_DISCLAIMER });
}));

router.get('/features', asyncHandler(async (req, res) => {
  const data = await forwardToFastAPI('/api/alzheimers/features', 'GET', null, {
    configuration: req.query.configuration || 'full_assessment',
  });
  res.status(200).json({ success: true, data, disclaimer: RESEARCH_DISCLAIMER });
}));

router.get('/models', asyncHandler(async (req, res) => {
  const data = await forwardToFastAPI('/api/alzheimers/models');
  res.status(200).json({ success: true, data, disclaimer: RESEARCH_DISCLAIMER });
}));

router.get('/metrics', asyncHandler(async (req, res) => {
  const data = await forwardToFastAPI('/api/alzheimers/metrics', 'GET', null, {
    configuration: req.query.configuration || 'full_assessment',
  });
  res.status(200).json({ success: true, data, disclaimer: RESEARCH_DISCLAIMER });
}));

router.get('/benchmarking', asyncHandler(async (req, res) => {
  const data = await forwardToFastAPI('/api/alzheimers/benchmarking');
  res.status(200).json({ success: true, data, disclaimer: RESEARCH_DISCLAIMER });
}));

router.post('/predict', asyncHandler(async (req, res) => {
  const data = await forwardToFastAPI('/api/alzheimers/predict', 'POST', req.body);

  // Only persist prediction if user explicitly consented AND is authenticated
  if (req.body?.consent_to_store === true && mongoose.connection.readyState === 1) {
    const user = await resolveOptionalUser(req);
    if (user && user._id) {
      try {
        await Prediction.create({
          user: user._id,
          diseaseSlug: 'alzheimers',
          modelSlug: `${data.configuration}-${data.model_version}`,
          modelName: data.model_architecture,
          modelParadigm: data.model_architecture.toLowerCase().includes('hybrid') ? 'hybrid' : 'classical',
          modelVersion: data.model_version,
          predictedClass: data.predicted_label,
          predictionScore: data.positive_probability,
          confidencePct: Math.round(data.positive_probability * 10000) / 100,
          threshold: data.classification_threshold,
          inferenceTimeMs: data.inference_time_ms,
          featureCount: Object.keys(req.body.features || {}).length,
          mlServiceStatus: 'success',
        });
      } catch (dbErr) {
        logger.warn('Optional Alzheimer prediction persistence failed:', { message: dbErr.message });
      }
    }
  }

  res.status(200).json({ success: true, ...data, disclaimer: RESEARCH_DISCLAIMER });
}));

router.get('/explainability/health', asyncHandler(async (req, res) => {
  const data = await forwardToFastAPI('/api/alzheimers/explainability/health');
  res.status(200).json({ success: true, data, disclaimer: RESEARCH_DISCLAIMER });
}));

router.get('/explainability/configurations', asyncHandler(async (req, res) => {
  const data = await forwardToFastAPI('/api/alzheimers/explainability/configurations');
  res.status(200).json({ success: true, data, disclaimer: RESEARCH_DISCLAIMER });
}));

router.get('/explainability/model', asyncHandler(async (req, res) => {
  const data = await forwardToFastAPI('/api/alzheimers/explainability/model', 'GET', null, {
    configuration: req.query.configuration || 'full_assessment',
  });
  res.status(200).json({ success: true, data, disclaimer: RESEARCH_DISCLAIMER });
}));

router.get('/explainability/features', asyncHandler(async (req, res) => {
  const data = await forwardToFastAPI('/api/alzheimers/explainability/features', 'GET', null, {
    configuration: req.query.configuration || 'full_assessment',
  });
  res.status(200).json({ success: true, data, disclaimer: RESEARCH_DISCLAIMER });
}));

router.get('/explainability/global', asyncHandler(async (req, res) => {
  const data = await forwardToFastAPI('/api/alzheimers/explainability/global', 'GET', null, {
    configuration: req.query.configuration || 'full_assessment',
  });
  res.status(200).json({ success: true, ...data, disclaimer: RESEARCH_DISCLAIMER });
}));

router.post('/explainability/local', asyncHandler(async (req, res) => {
  const data = await forwardToFastAPI('/api/alzheimers/explainability/local', 'POST', req.body);
  res.status(200).json({ success: true, ...data, disclaimer: RESEARCH_DISCLAIMER });
}));

module.exports = router;
