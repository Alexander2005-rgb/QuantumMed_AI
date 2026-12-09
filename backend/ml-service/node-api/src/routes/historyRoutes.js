const express = require('express');
const router = express.Router();
const { protect } = require('../middleware/authMiddleware');
const {
  getPredictionHistory,
  getPredictionById,
  deletePrediction,
  deleteAllHistory,
} = require('../controllers/predictionController');
const asyncHandler = require('express-async-handler');
const predictionService = require('../services/predictionService');
const { RESEARCH_DISCLAIMER } = require('../utils/constants');

// GET /api/history - Paginated history for current user (supports disease, modelSlug, startDate, endDate, configuration query params)
router.get('/', protect, getPredictionHistory);

// DELETE /api/history - Delete ALL prediction history for the current user
router.delete('/', protect, deleteAllHistory);

// GET /api/history/disease/:diseaseType - Filter history by disease
router.get(
  '/disease/:diseaseType',
  protect,
  asyncHandler(async (req, res) => {
    const { page, limit } = req.query;
    const diseaseSlug = req.params.diseaseType;

    const result = await predictionService.getPredictionHistory(req.user._id, {
      page,
      limit,
      diseaseSlug,
    });

    return res.status(200).json({
      success: true,
      data: result,
      disclaimer: RESEARCH_DISCLAIMER,
    });
  })
);

// GET /api/history/:id - Single prediction details
router.get('/:id', protect, getPredictionById);

// DELETE /api/history/:id - Delete prediction record
router.delete('/:id', protect, deletePrediction);

module.exports = router;
