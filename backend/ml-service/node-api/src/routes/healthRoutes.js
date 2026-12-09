const express = require('express');
const { getDBStatus } = require('../config/database');
const { RESEARCH_DISCLAIMER } = require('../utils/constants');
const env = require('../config/env');

const router = express.Router();

/**
 * @route   GET /api/health
 * @desc    Comprehensive system and database health check
 * @access  Public
 */
router.get('/health', async (req, res) => {
  const dbStatus = await getDBStatus();
  const uptimeSeconds = Math.floor(process.uptime());

  const isHealthy = dbStatus.connected;
  const statusCode = isHealthy ? 200 : 503;

  res.status(statusCode).json({
    success: isHealthy,
    status: isHealthy ? 'healthy' : 'degraded',
    service: 'QuantumMed-AI Node API',
    version: '1.0.0',
    timestamp: new Date().toISOString(),
    uptimeSeconds,
    environment: env.NODE_ENV,
    database: dbStatus,
    system: {
      nodeVersion: process.version,
      memoryUsageMB: Math.round(process.memoryUsage().heapUsed / 1024 / 1024),
      platform: process.platform,
    },
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

/**
 * @route   GET /api
 * @desc    API root metadata & disclaimer
 * @access  Public
 */
router.get('/', (req, res) => {
  res.status(200).json({
    success: true,
    name: 'QuantumMed AI – Hybrid Quantum-Classical Platform API',
    version: '1.0.0',
    documentation: '/api/docs (coming soon)',
    status: 'online',
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

module.exports = router;

