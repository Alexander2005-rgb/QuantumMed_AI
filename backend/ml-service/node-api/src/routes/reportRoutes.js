const express = require('express');
const router = express.Router();
const multer = require('multer');
const { protect, authorize } = require('../middleware/authMiddleware');
const {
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
} = require('../controllers/reportController');

// Multer in-memory storage configuration for handling medical files
const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: 30 * 1024 * 1024, // 30 MB max for MRI scans / high-res PDF
  },
});

// ─── Clinical Report Upload, OCR & Morphometric Extraction ───────────────────
// Accessible by user, researcher, and admin
router.post('/extract', protect, upload.single('report'), extractReportData);
router.post('/extract-all', protect, upload.single('report'), extractUnifiedReportData);
router.post('/extract-batch', protect, upload.array('reports', 15), extractBatchReportData);
router.post('/feedback', protect, submitExtractionFeedback);

// ─── Research & Benchmarking Routes ───────────────────────────────────────────
// High-level summary viewable by authenticated users
router.get('/benchmarking/summary', protect, getBenchmarkingSummary);

// Deep statistical, paired t-test, repeated runs & held-out evaluations (Researcher & Admin only)
router.get('/benchmarking/paired', protect, authorize('researcher', 'admin'), getPairedStatistics);
router.get('/benchmarking/runs', protect, authorize('researcher', 'admin'), getRepeatedRuns);
router.get('/final-evaluation', protect, authorize('researcher', 'admin'), getFinalEvaluation);

// ─── User-Specific Prediction Report Generation ──────────────────────────────
router.post('/generate/:predictionId', protect, generateReport);
router.get('/:id', protect, getReportById);

module.exports = router;
