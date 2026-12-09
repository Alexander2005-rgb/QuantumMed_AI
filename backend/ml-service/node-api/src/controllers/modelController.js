const modelService = require('../services/modelService');
const { RESEARCH_DISCLAIMER } = require('../utils/constants');

/**
 * @desc    Get all models matching filters
 * @route   GET /api/models
 * @access  Public
 */
async function getModels(req, res, next) {
  try {
    const { diseaseSlug, modelType, framework, isActive } = req.query;
    const models = await modelService.getAllModels({
      diseaseSlug,
      modelType,
      framework,
      isActive,
    });

    res.status(200).json({
      success: true,
      count: models.length,
      data: models,
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

/**
 * @desc    Get single model by ID or slug
 * @route   GET /api/models/:id
 * @access  Public
 */
async function getModel(req, res, next) {
  try {
    const model = await modelService.getModelByIdOrSlug(req.params.id);

    res.status(200).json({
      success: true,
      data: model,
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

/**
 * @desc    Compare all models evaluated on a disease module
 * @route   GET /api/models/compare
 * @access  Public
 */
async function compareModels(req, res, next) {
  try {
    const diseaseSlug = req.query.diseaseSlug || 'breast-cancer-wdbc';
    const comparison = await modelService.compareModels(diseaseSlug);

    res.status(200).json({
      success: true,
      data: comparison,
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

module.exports = {
  getModels,
  getModel,
  compareModels,
};

