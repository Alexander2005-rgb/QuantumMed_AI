const diseaseService = require('../services/diseaseService');
const { RESEARCH_DISCLAIMER } = require('../utils/constants');

/**
 * @desc    Get all available disease modules
 * @route   GET /api/diseases
 * @access  Public
 */
async function getDiseases(req, res, next) {
  try {
    const { status } = req.query;
    const diseases = await diseaseService.getAllDiseases({ status });

    res.status(200).json({
      success: true,
      count: diseases.length,
      data: diseases,
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

/**
 * @desc    Get single disease module by ID or slug
 * @route   GET /api/diseases/:id
 * @access  Public
 */
async function getDisease(req, res, next) {
  try {
    const disease = await diseaseService.getDiseaseByIdOrSlug(req.params.id);

    res.status(200).json({
      success: true,
      data: disease,
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

/**
 * @desc    Create new disease module
 * @route   POST /api/diseases
 * @access  Private/Admin
 */
async function createDisease(req, res, next) {
  try {
    const disease = await diseaseService.createDisease(req.body);

    res.status(201).json({
      success: true,
      message: 'Disease module created successfully.',
      data: disease,
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

module.exports = {
  getDiseases,
  getDisease,
  createDisease,
};

