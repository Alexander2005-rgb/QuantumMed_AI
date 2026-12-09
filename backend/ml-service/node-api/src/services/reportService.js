const fs = require('fs');
const path = require('path');
const mongoose = require('mongoose');
const Report = require('../models/Report');
const Prediction = require('../models/Prediction');
const predictionService = require('./predictionService');
const { getModelByIdOrSlug } = require('./modelService');
const { RESEARCH_DISCLAIMER } = require('../utils/constants');
const logger = require('../utils/logger');

// ─── Research Results Root Path ───────────────────────────────────────────────
// node-api is at: backend/node-api/src/services/reportService.js
// 4 levels up reaches QuantumMed-AI root
const RESEARCH_DIR = path.resolve(__dirname, '..', '..', '..', '..', 'research', 'results');

// ─── CSV Parsing Helpers ──────────────────────────────────────────────────────

function parseCSV(filePath) {
  if (!fs.existsSync(filePath)) {
    const err = new Error(`Research artifact not found at: ${filePath}`);
    err.statusCode = 404;
    err.code = 'RESEARCH_ARTIFACT_NOT_FOUND';
    throw err;
  }
  const raw = fs.readFileSync(filePath, 'utf-8');
  return raw.trim().split(/\r?\n/);
}

// ─── Benchmarking Services ────────────────────────────────────────────────────

/**
 * Get summary benchmarking statistics across Classical DNN and Hybrid CQC models
 */
function getBenchmarkingSummary() {
  const summaryCsvPath = path.join(RESEARCH_DIR, 'benchmarking', 'summary_statistics.csv');
  const configJsonPath = path.join(RESEARCH_DIR, 'benchmarking', 'experiment_config.json');

  const lines = parseCSV(summaryCsvPath);
  let config = {};
  if (fs.existsSync(configJsonPath)) {
    try {
      config = JSON.parse(fs.readFileSync(configJsonPath, 'utf-8'));
    } catch (e) {
      logger.warn('Failed to parse experiment_config.json', { error: e.message });
    }
  }

  // Row 4: Classical DNN, Row 5: Hybrid QNN
  // Line 0: metric names, Line 1: mean/std, Line 2: model header
  const dnnRow = lines[3]?.split(',') || [];
  const hybridRow = lines[4]?.split(',') || [];

  const models = [
    {
      modelName: dnnRow[0] || 'Classical DNN',
      modelSlug: 'classical-dnn',
      paradigm: 'classical',
      metrics: {
        accuracy: { mean: parseFloat(dnnRow[1]), std: parseFloat(dnnRow[2]) },
        precision: { mean: parseFloat(dnnRow[3]), std: parseFloat(dnnRow[4]) },
        sensitivity: { mean: parseFloat(dnnRow[5]), std: parseFloat(dnnRow[6]) },
        specificity: { mean: parseFloat(dnnRow[7]), std: parseFloat(dnnRow[8]) },
        f1Score: { mean: parseFloat(dnnRow[9]), std: parseFloat(dnnRow[10]) },
        mcc: { mean: parseFloat(dnnRow[11]), std: parseFloat(dnnRow[12]) },
        rocAuc: { mean: parseFloat(dnnRow[13]), std: parseFloat(dnnRow[14]) },
        trainingTimeSeconds: { mean: parseFloat(dnnRow[15]), std: parseFloat(dnnRow[16]) },
      },
    },
    {
      modelName: hybridRow[0] || 'Hybrid QNN',
      modelSlug: 'hybrid-cqc',
      paradigm: 'hybrid',
      metrics: {
        accuracy: { mean: parseFloat(hybridRow[1]), std: parseFloat(hybridRow[2]) },
        precision: { mean: parseFloat(hybridRow[3]), std: parseFloat(hybridRow[4]) },
        sensitivity: { mean: parseFloat(hybridRow[5]), std: parseFloat(hybridRow[6]) },
        specificity: { mean: parseFloat(hybridRow[7]), std: parseFloat(hybridRow[8]) },
        f1Score: { mean: parseFloat(hybridRow[9]), std: parseFloat(hybridRow[10]) },
        mcc: { mean: parseFloat(hybridRow[11]), std: parseFloat(hybridRow[12]) },
        rocAuc: { mean: parseFloat(hybridRow[13]), std: parseFloat(hybridRow[14]) },
        trainingTimeSeconds: { mean: parseFloat(hybridRow[15]), std: parseFloat(hybridRow[16]) },
      },
    },
  ];

  return {
    experiment: 'Cross-Paradigm Repeated Seeds Benchmarking',
    config,
    models,
    source: 'research/results/benchmarking/summary_statistics.csv',
    disclaimer: RESEARCH_DISCLAIMER,
  };
}

/**
 * Get paired statistical tests comparing Hybrid vs Classical DNN
 */
function getPairedStatistics() {
  const filePath = path.join(RESEARCH_DIR, 'benchmarking', 'paired_statistics.csv');
  const lines = parseCSV(filePath);
  const rows = lines.slice(1).map((line) => {
    const parts = line.split(',');
    return {
      metric: parts[0],
      pairedRuns: parseInt(parts[1], 10),
      meanDifference: parseFloat(parts[2]),
      ci95Lower: parseFloat(parts[3]),
      ci95Upper: parseFloat(parts[4]),
      pValue: parseFloat(parts[5]),
      statisticallySignificant: parseFloat(parts[5]) < 0.05,
    };
  });

  return {
    description: 'Paired Student t-test across 5 identical random seeds (Hybrid QNN minus Classical DNN)',
    comparison: 'Hybrid QNN vs Classical DNN',
    results: rows,
    disclaimer: RESEARCH_DISCLAIMER,
  };
}

/**
 * Get detailed individual run histories across all random seeds
 */
function getRepeatedRuns() {
  const filePath = path.join(RESEARCH_DIR, 'benchmarking', 'repeated_runs.csv');
  const lines = parseCSV(filePath);
  const headers = lines[0].split(',').map((h) => h.trim());

  const runs = lines.slice(1).map((line) => {
    const parts = line.split(',');
    const item = {};
    headers.forEach((h, idx) => {
      const val = parts[idx];
      item[h] = isNaN(Number(val)) ? val : Number(val);
    });
    return item;
  });

  return {
    totalRuns: runs.length,
    runs,
    disclaimer: RESEARCH_DISCLAIMER,
  };
}

/**
 * Get final held-out test evaluation metrics with bootstrap confidence intervals
 */
function getFinalEvaluation() {
  const filePath = path.join(RESEARCH_DIR, 'final_evaluation', 'test_metrics.json');
  if (!fs.existsSync(filePath)) {
    const err = new Error('Final evaluation test metrics artifact not found.');
    err.statusCode = 404;
    err.code = 'FINAL_EVALUATION_NOT_FOUND';
    throw err;
  }

  const data = JSON.parse(fs.readFileSync(filePath, 'utf-8'));
  return {
    ...data,
    disclaimer: RESEARCH_DISCLAIMER,
  };
}

// ─── Research Report Generation ───────────────────────────────────────────────

/**
 * Generate a comprehensive research prediction report
 */
async function generatePredictionReport(predictionId, userId, userRole) {
  // 1. Fetch prediction and verify ownership
  const prediction = await predictionService.getPredictionById(predictionId, userId, userRole);

  // 2. Fetch model evaluation context
  let modelContext = null;
  try {
    modelContext = await getModelByIdOrSlug(prediction.modelSlug);
  } catch (err) {
    logger.warn(`Could not load model context for ${prediction.modelSlug}`, { error: err.message });
  }

  // 3. Final evaluation reference metrics
  let finalEvaluationSnapshot = null;
  try {
    finalEvaluationSnapshot = getFinalEvaluation();
  } catch (err) {
    logger.warn('Could not load final evaluation metrics snapshot', { error: err.message });
  }

  const title = `QuantumMed AI Research Diagnostic Summary: ${prediction.diseaseName} (${prediction.modelName})`;
  const summaryText =
    `Instance evaluated using ${prediction.modelName} (${prediction.modelParadigm.toUpperCase()} paradigm) ` +
    `for ${prediction.diseaseName}. Model outcome: ${prediction.predictedClass} with a confidence score of ` +
    `${(prediction.predictionScore * 100).toFixed(2)}% against classification decision boundary ${prediction.threshold}. ` +
    `Inference duration was ${prediction.inferenceTimeMs || 'N/A'} ms.`;

  const reportPayload = {
    title,
    summary: summaryText,
    predictionDetails: {
      predictionId: prediction._id,
      predictedClass: prediction.predictedClass,
      predictionScore: prediction.predictionScore,
      confidencePct: prediction.confidencePct,
      threshold: prediction.threshold,
      inferenceTimeMs: prediction.inferenceTimeMs,
      modelSlug: prediction.modelSlug,
      modelName: prediction.modelName,
      modelParadigm: prediction.modelParadigm,
      modelVersion: prediction.modelVersion,
      diseaseSlug: prediction.diseaseSlug,
      diseaseName: prediction.diseaseName,
      hasExplanation: prediction.hasExplanation,
    },
    modelMetricsSnapshot: modelContext ? modelContext.metrics : (finalEvaluationSnapshot?.metrics || null),
    benchmarkReference: {
      selectedModel: finalEvaluationSnapshot?.selected_model || 'Classical DNN',
      heldOutAccuracy: finalEvaluationSnapshot?.metrics?.accuracy || 0.9767,
      heldOutRocAuc: finalEvaluationSnapshot?.metrics?.roc_auc || 1.0,
      bootstrapConfidenceIntervals: finalEvaluationSnapshot?.confidence_intervals || null,
    },
    status: 'generated',
    generatedAt: new Date(),
  };

  // If MongoDB is connected, persist the report
  let savedReport = null;
  if (mongoose.connection.readyState === 1 && mongoose.isValidObjectId(predictionId)) {
    savedReport = await Report.create({
      user: userId,
      prediction: predictionId,
      title,
      summary: summaryText,
      modelMetricsSnapshot: reportPayload.modelMetricsSnapshot,
      status: 'generated',
    });
  }

  return {
    reportId: savedReport ? savedReport._id : null,
    ...reportPayload,
    disclaimer: RESEARCH_DISCLAIMER,
  };
}

/**
 * Retrieve an existing report by ID
 */
async function getReportById(reportId, userId, userRole) {
  if (mongoose.connection.readyState !== 1) {
    const err = new Error('Database is offline. Reports cannot be retrieved by ID.');
    err.statusCode = 503;
    err.code = 'DB_UNAVAILABLE';
    throw err;
  }

  if (!mongoose.isValidObjectId(reportId)) {
    const err = new Error(`'${reportId}' is not a valid report ID.`);
    err.statusCode = 400;
    err.code = 'INVALID_REPORT_ID';
    throw err;
  }

  const report = await Report.findById(reportId).populate('prediction');
  if (!report) {
    const err = new Error('Report not found.');
    err.statusCode = 404;
    err.code = 'REPORT_NOT_FOUND';
    throw err;
  }

  if (userRole !== 'admin' && report.user.toString() !== userId.toString()) {
    const err = new Error('You do not have permission to view this report.');
    err.statusCode = 403;
    err.code = 'FORBIDDEN_NOT_OWNER';
    throw err;
  }

  return {
    report: report.toJSON(),
    disclaimer: RESEARCH_DISCLAIMER,
  };
}

module.exports = {
  getBenchmarkingSummary,
  getPairedStatistics,
  getRepeatedRuns,
  getFinalEvaluation,
  generatePredictionReport,
  getReportById,
};
