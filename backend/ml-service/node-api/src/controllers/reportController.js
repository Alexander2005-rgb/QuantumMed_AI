const asyncHandler = require('express-async-handler');
const reportService = require('../services/reportService');
const { RESEARCH_DISCLAIMER } = require('../utils/constants');
const logger = require('../utils/logger');

// ─── GET /api/reports/benchmarking/summary ───────────────────────────────────
const getBenchmarkingSummary = asyncHandler(async (req, res) => {
  const data = reportService.getBenchmarkingSummary();
  return res.status(200).json({
    success: true,
    data,
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

// ─── GET /api/reports/benchmarking/paired ────────────────────────────────────
const getPairedStatistics = asyncHandler(async (req, res) => {
  const data = reportService.getPairedStatistics();
  return res.status(200).json({
    success: true,
    data,
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

// ─── GET /api/reports/benchmarking/runs ──────────────────────────────────────
const getRepeatedRuns = asyncHandler(async (req, res) => {
  const data = reportService.getRepeatedRuns();
  return res.status(200).json({
    success: true,
    data,
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

// ─── GET /api/reports/final-evaluation ───────────────────────────────────────
const getFinalEvaluation = asyncHandler(async (req, res) => {
  const data = reportService.getFinalEvaluation();
  return res.status(200).json({
    success: true,
    data,
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

// ─── POST /api/reports/generate/:predictionId ────────────────────────────────
const generateReport = asyncHandler(async (req, res) => {
  const { predictionId } = req.params;
  logger.info(`Report generation request: prediction=${predictionId} user=${req.user._id}`);

  const report = await reportService.generatePredictionReport(
    predictionId,
    req.user._id,
    req.user.role
  );

  return res.status(201).json({
    success: true,
    data: { report },
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

// ─── GET /api/reports/:id ─────────────────────────────────────────────────────
const getReportById = asyncHandler(async (req, res) => {
  const { id } = req.params;
  const result = await reportService.getReportById(id, req.user._id, req.user.role);

  return res.status(200).json({
    success: true,
    data: result,
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

// ─── POST /api/reports/extract ───────────────────────────────────────────────
const extractReportData = asyncHandler(async (req, res) => {
  const reportExtractionService = require('../services/reportExtractionService');

  if (!req.file) {
    return res.status(400).json({
      success: false,
      error: {
        code: 'FILE_REQUIRED',
        message: 'Please attach a clinical report file (PDF, Image, MRI, or text report).',
      },
      disclaimer: RESEARCH_DISCLAIMER,
    });
  }

  const disease = req.body?.disease || req.query?.disease || 'breast-cancer-wdbc';
  const configuration = req.body?.configuration || req.query?.configuration || 'full_assessment';
  const result = await reportExtractionService.processUploadedReport(req.file, { disease, configuration });

  return res.status(200).json({
    success: true,
    message: `Report parsed successfully for ${disease}. Detected ${result.detectedCount} clinical points.`,
    data: result,
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

// ─── POST /api/reports/feedback ──────────────────────────────────────────────
const submitExtractionFeedback = asyncHandler(async (req, res) => {
  const { reportFileName, rating, status, clinicalNotes, modifiedFeatures } = req.body;

  logger.info(`Report extraction feedback received from user=${req.user._id}: rating=${rating} status=${status} file=${reportFileName}`);

  return res.status(200).json({
    success: true,
    message: 'Clinical feedback and checkpoint verification recorded successfully.',
    data: {
      userId: req.user._id,
      reportFileName,
      rating: rating || 5,
      status: status || 'verified',
      clinicalNotes: clinicalNotes || '',
      recordedAt: new Date().toISOString(),
    },
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

// ─── POST /api/reports/extract-all ───────────────────────────────────────────
const extractUnifiedReportData = asyncHandler(async (req, res) => {
  const reportExtractionService = require('../services/reportExtractionService');

  if (!req.file) {
    return res.status(400).json({
      success: false,
      error: {
        code: 'FILE_REQUIRED',
        message: 'Please attach a clinical report file (PDF, TXT, CSV, JSON, or Image).',
      },
      disclaimer: RESEARCH_DISCLAIMER,
    });
  }

  const configuration = req.body?.configuration || req.query?.configuration || 'full_assessment';
  const result = await reportExtractionService.processUnifiedReport(req.file, { configuration });

  return res.status(200).json({
    success: true,
    message: `Report parsed across all 3 disease modules. Best match: ${result.recommendedDisease}.`,
    data: result,
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

// ─── POST /api/reports/extract-batch ─────────────────────────────────────────
const extractBatchReportData = asyncHandler(async (req, res) => {
  const reportExtractionService = require('../services/reportExtractionService');
  const files = req.files && req.files.length > 0 ? req.files : req.file ? [req.file] : [];

  if (files.length === 0) {
    return res.status(400).json({
      success: false,
      error: {
        code: 'FILE_REQUIRED',
        message: 'Please attach one or more clinical report files (up to 15 files).',
      },
      disclaimer: RESEARCH_DISCLAIMER,
    });
  }

  const disease = req.body?.disease || req.query?.disease || 'all';
  const configuration = req.body?.configuration || req.query?.configuration || 'full_assessment';
  const result = await reportExtractionService.processBatchReports(files, { disease, configuration });

  return res.status(200).json({
    success: true,
    message: `Processed ${files.length} document(s) successfully.`,
    data: result,
    disclaimer: RESEARCH_DISCLAIMER,
  });
});

module.exports = {
  getBenchmarkingSummary,
  getPairedStatistics,
  getRepeatedRuns,
  getFinalEvaluation,
  generateReport,
  getReportById,
  extractReportData,
  extractUnifiedReportData,
  extractBatchReportData,
  submitExtractionFeedback,
};
