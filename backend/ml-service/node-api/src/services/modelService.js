const mongoose = require('mongoose');
const ModelRegistry = require('../models/ModelRegistry');
const { SEED_MODELS } = require('../config/seedData');
const logger = require('../utils/logger');

/**
 * Ensures seed models exist in MongoDB if database is connected
 */
async function ensureModelsSeeded() {
  if (mongoose.connection.readyState !== 1) return;

  try {
    const count = await ModelRegistry.countDocuments();
    if (count === 0) {
      logger.info('Initializing Model Registry in MongoDB with verified research checkpoints...');
      await ModelRegistry.insertMany(SEED_MODELS);
      logger.info(`Successfully seeded ${SEED_MODELS.length} verified research models.`);
    }
  } catch (error) {
    logger.warn('Could not auto-seed models:', { error: error.message });
  }
}

/**
 * Retrieve models matching query filters (diseaseSlug, modelType, framework, isActive)
 */
async function getAllModels(filters = {}) {
  await ensureModelsSeeded();

  const query = {};
  if (filters.diseaseSlug) query.diseaseSlug = filters.diseaseSlug.toLowerCase();
  if (filters.modelType) query.modelType = filters.modelType;
  if (filters.framework) query.framework = filters.framework;
  if (filters.isActive !== undefined) query.isActive = filters.isActive === 'true' || filters.isActive === true;

  if (mongoose.connection.readyState === 1) {
    const models = await ModelRegistry.find(query).sort({ isDefault: -1, 'metrics.accuracy': -1 });
    if (models && models.length > 0) {
      return models;
    }
  }

  // Fallback to in-memory catalog
  let fallback = SEED_MODELS;
  if (filters.diseaseSlug) {
    fallback = fallback.filter((m) => m.diseaseSlug === filters.diseaseSlug.toLowerCase());
  }
  if (filters.modelType) {
    fallback = fallback.filter((m) => m.modelType === filters.modelType);
  }
  if (filters.framework) {
    fallback = fallback.filter((m) => m.framework === filters.framework);
  }
  if (filters.isActive !== undefined) {
    const activeBool = filters.isActive === 'true' || filters.isActive === true;
    fallback = fallback.filter((m) => m.isActive === activeBool);
  }

  return fallback;
}

/**
 * Retrieve a specific model by MongoDB ID or slug
 */
async function getModelByIdOrSlug(idOrSlug) {
  await ensureModelsSeeded();

  let model = null;

  if (mongoose.connection.readyState === 1) {
    if (mongoose.isValidObjectId(idOrSlug)) {
      model = await ModelRegistry.findById(idOrSlug);
    }
    if (!model) {
      model = await ModelRegistry.findOne({ slug: idOrSlug.toLowerCase() });
    }
  }

  // Fallback to in-memory catalog
  if (!model) {
    model = SEED_MODELS.find(
      (m) => m.slug === idOrSlug.toLowerCase() || m._id === idOrSlug
    );
  }

  if (!model) {
    const error = new Error(`Model '${idOrSlug}' was not found in registry.`);
    error.statusCode = 404;
    error.code = 'MODEL_NOT_FOUND';
    throw error;
  }

  return model;
}

/**
 * Generate empirical benchmarking comparison across all paradigms
 */
async function compareModels(diseaseSlug = 'breast-cancer-wdbc') {
  const models = await getAllModels({ diseaseSlug, isActive: true });

  const paradigmGroups = {
    classical: [],
    quantum: [],
    hybrid: [],
  };

  models.forEach((m) => {
    const paradigm = m.modelType;
    if (paradigmGroups[paradigm]) {
      paradigmGroups[paradigm].push({
        slug: m.slug,
        modelName: m.modelName,
        framework: m.framework,
        accuracy: m.metrics?.accuracy ?? null,
        precision: m.metrics?.precision ?? null,
        sensitivity: m.metrics?.sensitivity ?? null,
        specificity: m.metrics?.specificity ?? null,
        f1_score: m.metrics?.f1_score ?? null,
        roc_auc: m.metrics?.roc_auc ?? null,
        mcc: m.metrics?.mcc ?? null,
        trainingTimeSeconds: m.metrics?.trainingTimeSeconds ?? null,
        qubits: m.architectureDetails?.qubits ?? null,
        trainableParameters: m.architectureDetails?.trainableParameters ?? null,
        isDefault: m.isDefault ?? false,
        confidenceIntervals: m.confidenceIntervals || null,
      });
    }
  });

  // Calculate empirical summary metrics per paradigm
  function calculateAverages(list) {
    if (!list.length) return null;
    const validAcc = list.filter((m) => m.accuracy !== null).map((m) => m.accuracy);
    const validAuc = list.filter((m) => m.roc_auc !== null).map((m) => m.roc_auc);
    const validTime = list.filter((m) => m.trainingTimeSeconds !== null).map((m) => m.trainingTimeSeconds);

    return {
      count: list.length,
      meanAccuracy: validAcc.length ? Number((validAcc.reduce((a, b) => a + b, 0) / validAcc.length).toFixed(4)) : null,
      meanRocAuc: validAuc.length ? Number((validAuc.reduce((a, b) => a + b, 0) / validAuc.length).toFixed(4)) : null,
      meanTrainingTimeSeconds: validTime.length ? Number((validTime.reduce((a, b) => a + b, 0) / validTime.length).toFixed(2)) : null,
    };
  }

  const summary = {
    classical: calculateAverages(paradigmGroups.classical),
    quantum: calculateAverages(paradigmGroups.quantum),
    hybrid: calculateAverages(paradigmGroups.hybrid),
  };

  const selectedModel = models.find((m) => m.isDefault) || models[0];

  return {
    diseaseSlug,
    totalModelsEvaluated: models.length,
    selectedModel: {
      slug: selectedModel?.slug,
      name: selectedModel?.modelName,
      type: selectedModel?.modelType,
      checkpoint: selectedModel?.checkpointIdentifier,
      accuracy: selectedModel?.metrics?.accuracy,
      roc_auc: selectedModel?.metrics?.roc_auc,
    },
    comparison: paradigmGroups,
    paradigmSummary: summary,
    protocolNotes: [
      'All models trained and validated on identical WDBC train/validation split (Seed 42).',
      'Quantum models utilize PCA dimensionality reduction (4 components, 79.3% variance explained).',
      'Classical DNN and Hybrid CQC architectures independently cross-validated over repeated seeds.',
      'Research Benchmarking: No quantum advantage claimed; results represent empirical scientific comparison.',
    ],
  };
}

module.exports = {
  ensureModelsSeeded,
  getAllModels,
  getModelByIdOrSlug,
  compareModels,
};

