const mongoose = require('mongoose');
const Disease = require('../models/Disease');
const { SEED_DISEASES } = require('../config/seedData');
const logger = require('../utils/logger');

/**
 * Ensures seed diseases exist in MongoDB if database is connected
 */
async function ensureDiseasesSeeded() {
  if (mongoose.connection.readyState !== 1) return;

  try {
    const count = await Disease.countDocuments();
    if (count === 0) {
      logger.info('Initializing Disease Registry in MongoDB with verified seed modules...');
      await Disease.insertMany(SEED_DISEASES);
      logger.info(`Successfully seeded ${SEED_DISEASES.length} disease modules.`);
    }
  } catch (error) {
    logger.warn('Could not auto-seed diseases:', { error: error.message });
  }
}

/**
 * Retrieve all disease modules, with optional status filter
 */
async function getAllDiseases(filters = {}) {
  await ensureDiseasesSeeded();

  const query = {};
  if (filters.status) {
    query.status = filters.status;
  }

  if (mongoose.connection.readyState === 1) {
    const diseases = await Disease.find(query).sort({ status: 1, name: 1 });
    if (diseases && diseases.length > 0) {
      return diseases;
    }
  }

  // In-memory fallback if MongoDB is in offline mode or during tests
  let fallback = SEED_DISEASES;
  if (filters.status) {
    fallback = fallback.filter((d) => d.status === filters.status);
  }
  return fallback;
}

/**
 * Retrieve a specific disease module by MongoDB ID or slug
 */
async function getDiseaseByIdOrSlug(idOrSlug) {
  await ensureDiseasesSeeded();

  let disease = null;

  if (mongoose.connection.readyState === 1) {
    if (mongoose.isValidObjectId(idOrSlug)) {
      disease = await Disease.findById(idOrSlug);
    }
    if (!disease) {
      disease = await Disease.findOne({ slug: idOrSlug.toLowerCase() });
    }
  }

  // Fallback to in-memory seed catalog
  if (!disease) {
    disease = SEED_DISEASES.find(
      (d) => d.slug === idOrSlug.toLowerCase() || d._id === idOrSlug
    );
  }

  if (!disease) {
    const error = new Error(`Disease module '${idOrSlug}' was not found in registry.`);
    error.statusCode = 404;
    error.code = 'DISEASE_NOT_FOUND';
    throw error;
  }

  return disease;
}

/**
 * Create a new disease module (Admin only)
 */
async function createDisease(diseaseData) {
  const existing = await Disease.findOne({ slug: diseaseData.slug.toLowerCase() });
  if (existing) {
    const error = new Error(`Disease with slug '${diseaseData.slug}' already exists.`);
    error.statusCode = 409;
    error.code = 'DISEASE_SLUG_CONFLICT';
    throw error;
  }

  const disease = await Disease.create({
    ...diseaseData,
    slug: diseaseData.slug.toLowerCase(),
  });

  logger.info(`New disease registered by Admin: [${disease.slug}] ${disease.name}`);
  return disease;
}

module.exports = {
  ensureDiseasesSeeded,
  getAllDiseases,
  getDiseaseByIdOrSlug,
  createDisease,
};

