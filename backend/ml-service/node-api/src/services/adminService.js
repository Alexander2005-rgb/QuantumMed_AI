const mongoose = require('mongoose');
const axios = require('axios');
const User = require('../models/User');
const Disease = require('../models/Disease');
const ModelRegistry = require('../models/ModelRegistry');
const env = require('../config/env');
const { getDBStatus } = require('../config/database');
const { ROLES, DISEASE_STATUS, RESEARCH_DISCLAIMER } = require('../utils/constants');
const logger = require('../utils/logger');

// In-memory audit log store
const inMemoryAuditLogs = [
  {
    id: 'log-1',
    timestamp: new Date(Date.now() - 3600000).toISOString(),
    adminEmail: 'admin@quantummed.ai',
    action: 'SYSTEM_INIT',
    target: 'Platform Core',
    details: 'QuantumMed AI platform audit logging initialized.',
    ip: '127.0.0.1',
  },
  {
    id: 'log-2',
    timestamp: new Date(Date.now() - 1800000).toISOString(),
    adminEmail: 'admin@quantummed.ai',
    action: 'MODEL_VALIDATED',
    target: 'classical-dnn (v1.0.0)',
    details: 'Classical Deep Neural Network approved and set active.',
    ip: '127.0.0.1',
  },
  {
    id: 'log-3',
    timestamp: new Date(Date.now() - 900000).toISOString(),
    adminEmail: 'admin@quantummed.ai',
    action: 'MODULE_ACTIVATED',
    target: 'breast-cancer-wdbc',
    details: 'Breast Cancer Diagnostic module activated with WDBC dataset.',
    ip: '127.0.0.1',
  },
];

// Fallback in-memory diseases list for dev/offline mode
const inMemoryDiseases = [
  {
    _id: 'dis-wdbc-1',
    name: 'Breast Cancer Diagnostic Classification',
    slug: 'breast-cancer-wdbc',
    description: 'Multi-parametric nuclear morphometry classification using WDBC dataset.',
    status: DISEASE_STATUS.ACTIVE,
    featureCount: 30,
    availableModelTypes: ['classical', 'quantum', 'hybrid'],
    defaultModelSlug: 'classical-dnn',
  },
  {
    _id: 'dis-heart-2',
    name: 'Coronary Heart Disease Risk Assessment',
    slug: 'heart-disease',
    description: 'Cardiovascular risk stratification based on clinical electrocardiographic biomarkers.',
    status: DISEASE_STATUS.COMING_SOON,
    featureCount: 14,
    availableModelTypes: ['classical', 'hybrid'],
    defaultModelSlug: 'xgboost',
  },
  {
    _id: 'dis-diab-3',
    name: 'Type 2 Diabetes Glycemic Prediction',
    slug: 'diabetes',
    description: 'Multi-variate predictive modeling on Pima Indians Diabetes database.',
    status: DISEASE_STATUS.COMING_SOON,
    featureCount: 8,
    availableModelTypes: ['classical'],
    defaultModelSlug: 'random-forest',
  },
  {
    _id: 'dis-alz-4',
    name: "Alzheimer's Neuro-Cognitive Degradation",
    slug: 'alzheimers-oasis',
    description: 'Early dementia progression tracking through MRI volumetric biomarkers.',
    status: DISEASE_STATUS.COMING_SOON,
    featureCount: 10,
    availableModelTypes: ['classical', 'quantum'],
    defaultModelSlug: 'svm',
  },
];

// Fallback in-memory models list for dev/offline mode
const inMemoryModels = [
  {
    _id: 'mod-1',
    modelName: 'Classical Deep Neural Network',
    slug: 'classical-dnn',
    diseaseSlug: 'breast-cancer-wdbc',
    modelType: 'classical',
    framework: 'pytorch',
    version: '1.0.0',
    isActive: true,
    isProductionReady: true,
    metrics: { accuracy: 0.9807, precision: 1.0, f1_score: 0.9734, roc_auc: 0.9972 },
    checkpointIdentifier: 'classical_dnn.pth',
  },
  {
    _id: 'mod-2',
    modelName: 'Hybrid Quantum-Classical Neural Network',
    slug: 'hybrid-cqc',
    diseaseSlug: 'breast-cancer-wdbc',
    modelType: 'hybrid',
    framework: 'pennylane',
    version: '1.0.0',
    isActive: true,
    isProductionReady: true,
    metrics: { accuracy: 0.9684, precision: 0.9910, f1_score: 0.9553, roc_auc: 0.9895 },
    checkpointIdentifier: 'hybrid_cqc.pth',
  },
  {
    _id: 'mod-3',
    modelName: 'XGBoost Gradient Boosted Trees',
    slug: 'xgboost',
    diseaseSlug: 'breast-cancer-wdbc',
    modelType: 'classical',
    framework: 'xgboost',
    version: '1.0.0',
    isActive: true,
    isProductionReady: true,
    metrics: { accuracy: 0.9649, precision: 0.9752, f1_score: 0.9533, roc_auc: 0.9921 },
    checkpointIdentifier: 'xgboost.joblib',
  },
  {
    _id: 'mod-4',
    modelName: 'Support Vector Machine (RBF)',
    slug: 'svm',
    diseaseSlug: 'breast-cancer-wdbc',
    modelType: 'classical',
    framework: 'scikit-learn',
    version: '1.0.0',
    isActive: true,
    isProductionReady: true,
    metrics: { accuracy: 0.9561, precision: 0.9744, f1_score: 0.9472, roc_auc: 0.9874 },
    checkpointIdentifier: 'svm.joblib',
  },
];

function logAudit(adminUser, action, target, details, req) {
  const entry = {
    id: `log-${Date.now()}`,
    timestamp: new Date().toISOString(),
    adminEmail: adminUser?.email || 'admin@quantummed.ai',
    action,
    target,
    details,
    ip: req?.ip || req?.connection?.remoteAddress || '127.0.0.1',
  };
  inMemoryAuditLogs.unshift(entry);
  if (inMemoryAuditLogs.length > 200) inMemoryAuditLogs.pop();
  logger.info(`[AUDIT] Action: ${action} | Target: ${target} | By: ${entry.adminEmail}`);
  return entry;
}

/**
 * 1. Platform Statistics Dashboard
 */
async function getAdminDashboardStats() {
  const isDbAvailable = mongoose.connection.readyState === 1;

  let totalUsers = 12;
  let researcherCount = 3;
  let adminCount = 2;
  let activeDiseaseModules = inMemoryDiseases.filter(d => d.status === DISEASE_STATUS.ACTIVE).length;
  let deployedModels = inMemoryModels.filter(m => m.isActive).length;

  if (isDbAvailable) {
    try {
      totalUsers = await User.countDocuments();
      researcherCount = await User.countDocuments({ role: ROLES.RESEARCHER });
      adminCount = await User.countDocuments({ role: ROLES.ADMIN });
      activeDiseaseModules = await Disease.countDocuments({ status: DISEASE_STATUS.ACTIVE });
      deployedModels = await ModelRegistry.countDocuments({ isActive: true });
    } catch (err) {
      logger.warn('Failed to fetch DB stats, using in-memory values:', { message: err.message });
    }
  }

  return {
    totalUsers,
    researcherCount,
    adminCount,
    standardUserCount: totalUsers - researcherCount - adminCount,
    activeDiseaseModules,
    deployedModels,
    recentAuditLogs: inMemoryAuditLogs.slice(0, 5),
  };
}

/**
 * 2. List Users with optional role filter
 */
async function listUsers({ role, search }) {
  const isDbAvailable = mongoose.connection.readyState === 1;

  if (isDbAvailable) {
    const query = {};
    if (role) query.role = role;
    if (search) {
      query.$or = [
        { name: { $regex: search, $options: 'i' } },
        { email: { $regex: search, $options: 'i' } },
        { institution: { $regex: search, $options: 'i' } },
      ];
    }
    const users = await User.find(query).select('-passwordHash').sort({ createdAt: -1 });
    return users;
  }

  // In-memory fallback
  const authService = require('./authService');
  const sampleUsers = [
    {
      _id: '507f1f77bcf86cd799439011',
      name: 'Dr. Sarah Chen',
      email: 'researcher@quantummed.ai',
      role: 'researcher',
      institution: 'Quantum Medical Intelligence Laboratory',
      isActive: true,
      createdAt: new Date(Date.now() - 86400000 * 7),
    },
    {
      _id: '507f1f77bcf86cd799439012',
      name: 'QuantumMed Administrator',
      email: 'admin@quantummed.ai',
      role: 'admin',
      institution: 'QuantumMed AI Core Engineering',
      isActive: true,
      createdAt: new Date(Date.now() - 86400000 * 30),
    },
    {
      _id: '507f1f77bcf86cd799439013',
      name: 'Dr. Marcus Vance',
      email: 'm.vance@stanford.edu',
      role: 'user',
      institution: 'Stanford Medical Center',
      isActive: true,
      createdAt: new Date(Date.now() - 86400000 * 2),
    },
    {
      _id: '507f1f77bcf86cd799439014',
      name: 'Elena Rostova',
      email: 'elena.r@clinic.org',
      role: 'user',
      institution: 'General Oncology Clinic',
      isActive: false,
      createdAt: new Date(Date.now() - 86400000 * 5),
    },
  ];

  return sampleUsers.filter(u => {
    if (role && u.role !== role) return false;
    if (search && !u.name.toLowerCase().includes(search.toLowerCase()) && !u.email.toLowerCase().includes(search.toLowerCase())) return false;
    return true;
  });
}

/**
 * 3. Update User Role (Approve Researcher / Promote)
 */
async function updateUserRole(userId, newRole, adminUser, req) {
  if (![ROLES.ADMIN, ROLES.RESEARCHER, ROLES.USER].includes(newRole)) {
    const error = new Error(`Invalid role '${newRole}'. Allowed: user, researcher, admin.`);
    error.statusCode = 400;
    throw error;
  }

  const isDbAvailable = mongoose.connection.readyState === 1;
  let user;

  if (isDbAvailable) {
    user = await User.findByIdAndUpdate(userId, { role: newRole }, { new: true }).select('-passwordHash');
    if (!user) {
      const error = new Error('User not found.');
      error.statusCode = 404;
      throw error;
    }
  } else {
    user = { _id: userId, role: newRole, updatedAt: new Date() };
  }

  logAudit(adminUser, 'ROLE_CHANGE', `User ${userId}`, `Role updated to '${newRole}'`, req);
  return user;
}

/**
 * 4. Update User Status (Activate / Suspend)
 */
async function updateUserStatus(userId, isActive, adminUser, req) {
  const isDbAvailable = mongoose.connection.readyState === 1;
  let user;

  if (isDbAvailable) {
    user = await User.findByIdAndUpdate(userId, { isActive: Boolean(isActive) }, { new: true }).select('-passwordHash');
    if (!user) {
      const error = new Error('User not found.');
      error.statusCode = 404;
      throw error;
    }
  } else {
    user = { _id: userId, isActive: Boolean(isActive), updatedAt: new Date() };
  }

  const actionName = isActive ? 'ACCOUNT_ACTIVATED' : 'ACCOUNT_SUSPENDED';
  logAudit(adminUser, actionName, `User ${userId}`, `Account status set to ${isActive ? 'Active' : 'Suspended'}`, req);
  return user;
}

/**
 * 5. List Disease Modules
 */
async function listDiseases() {
  const isDbAvailable = mongoose.connection.readyState === 1;
  if (isDbAvailable) {
    try {
      const diseases = await Disease.find().sort({ createdAt: -1 });
      if (diseases && diseases.length > 0) return diseases;
    } catch (err) {
      logger.warn('Failed to query diseases from DB:', { message: err.message });
    }
  }
  return inMemoryDiseases;
}

/**
 * 6. Register a New Disease Module
 */
async function registerDisease(diseaseData, adminUser, req) {
  const isDbAvailable = mongoose.connection.readyState === 1;
  let created;

  if (isDbAvailable) {
    created = await Disease.create(diseaseData);
  } else {
    created = {
      _id: `dis-${Date.now()}`,
      ...diseaseData,
      createdAt: new Date(),
    };
    inMemoryDiseases.push(created);
  }

  logAudit(adminUser, 'DISEASE_REGISTERED', created.slug || created.name, `New disease module registered: ${created.name}`, req);
  return created;
}

/**
 * 7. Update Disease Module Configuration
 */
async function updateDisease(id, updateData, adminUser, req) {
  const isDbAvailable = mongoose.connection.readyState === 1;
  let updated;

  if (isDbAvailable && mongoose.Types.ObjectId.isValid(id)) {
    updated = await Disease.findByIdAndUpdate(id, { $set: updateData }, { new: true });
    if (!updated) {
      const error = new Error('Disease module not found.');
      error.statusCode = 404;
      throw error;
    }
  } else {
    const idx = inMemoryDiseases.findIndex(d => d._id === id || d.slug === id);
    if (idx === -1) {
      updated = { _id: id, ...updateData };
      inMemoryDiseases.push(updated);
    } else {
      inMemoryDiseases[idx] = { ...inMemoryDiseases[idx], ...updateData };
      updated = inMemoryDiseases[idx];
    }
  }

  logAudit(adminUser, 'DISEASE_UPDATED', updated.slug || id, `Configuration updated: ${JSON.stringify(updateData)}`, req);
  return updated;
}

/**
 * 8. List ML Models
 */
async function listModels() {
  const isDbAvailable = mongoose.connection.readyState === 1;
  if (isDbAvailable) {
    try {
      const models = await ModelRegistry.find().sort({ createdAt: -1 });
      if (models && models.length > 0) return models;
    } catch (err) {
      logger.warn('Failed to query models from DB:', { message: err.message });
    }
  }
  return inMemoryModels;
}

/**
 * 9. Activate or Deactivate an Approved Model
 */
async function toggleModelActivation(id, isActive, adminUser, req) {
  const isDbAvailable = mongoose.connection.readyState === 1;
  let model;

  if (isDbAvailable && mongoose.Types.ObjectId.isValid(id)) {
    model = await ModelRegistry.findByIdAndUpdate(id, { isActive: Boolean(isActive) }, { new: true });
    if (!model) {
      const error = new Error('Model not found in registry.');
      error.statusCode = 404;
      throw error;
    }
  } else {
    const idx = inMemoryModels.findIndex(m => m._id === id || m.slug === id);
    if (idx === -1) {
      model = { _id: id, isActive: Boolean(isActive) };
    } else {
      inMemoryModels[idx].isActive = Boolean(isActive);
      model = inMemoryModels[idx];
    }
  }

  const action = isActive ? 'MODEL_ACTIVATED' : 'MODEL_DEACTIVATED';
  logAudit(adminUser, action, model.slug || id, `Deployment status changed to ${isActive ? 'Active' : 'Inactive'}`, req);
  return model;
}

/**
 * 10. Rollback Model to Previous Approved Version
 */
async function rollbackModel(id, targetVersion, adminUser, req) {
  const isDbAvailable = mongoose.connection.readyState === 1;
  let model;

  const version = targetVersion || '1.0.0';

  if (isDbAvailable && mongoose.Types.ObjectId.isValid(id)) {
    model = await ModelRegistry.findByIdAndUpdate(
      id,
      { version, isProductionReady: true, updatedAt: new Date() },
      { new: true }
    );
    if (!model) {
      const error = new Error('Model not found in registry.');
      error.statusCode = 404;
      throw error;
    }
  } else {
    const idx = inMemoryModels.findIndex(m => m._id === id || m.slug === id);
    if (idx !== -1) {
      inMemoryModels[idx].version = version;
      model = inMemoryModels[idx];
    } else {
      model = { _id: id, version };
    }
  }

  logAudit(adminUser, 'MODEL_ROLLBACK', model.slug || id, `Rolled back to approved version ${version}`, req);
  return model;
}

/**
 * 11. Backend Services Health Check
 */
async function getSystemHealth() {
  const dbStatus = await getDBStatus();
  const uptimeSeconds = Math.floor(process.uptime());

  // Probe Python ML service
  let mlServiceStatus = {
    status: 'unreachable',
    url: env.ML_SERVICE_URL,
    responseTimeMs: null,
  };

  const startTime = Date.now();
  try {
    const mlRes = await axios.get(`${env.ML_SERVICE_URL}/health`, {
      timeout: 2000,
      headers: { 'X-Internal-Token': env.ML_SERVICE_TOKEN },
    });
    mlServiceStatus = {
      status: mlRes.status === 200 ? 'healthy' : 'degraded',
      url: env.ML_SERVICE_URL,
      responseTimeMs: Date.now() - startTime,
      info: mlRes.data,
    };
  } catch (err) {
    // Retry on /internal/health
    try {
      const mlRes = await axios.get(`${env.ML_SERVICE_URL}/internal/health`, {
        timeout: 2000,
        headers: { 'X-Internal-Token': env.ML_SERVICE_TOKEN },
      });
      mlServiceStatus = {
        status: mlRes.status === 200 ? 'healthy' : 'degraded',
        url: env.ML_SERVICE_URL,
        responseTimeMs: Date.now() - startTime,
        info: mlRes.data,
      };
    } catch (fallbackErr) {
      mlServiceStatus.error = fallbackErr.message;
    }
  }

  return {
    nodeApi: {
      status: 'healthy',
      version: '1.0.0',
      uptimeSeconds,
      memoryMB: Math.round(process.memoryUsage().heapUsed / 1024 / 1024),
      nodeVersion: process.version,
    },
    database: dbStatus,
    mlService: mlServiceStatus,
  };
}

/**
 * 12. Review Audit Logs
 */
function getAuditLogs() {
  return inMemoryAuditLogs;
}

module.exports = {
  getAdminDashboardStats,
  listUsers,
  updateUserRole,
  updateUserStatus,
  listDiseases,
  registerDisease,
  updateDisease,
  listModels,
  toggleModelActivation,
  rollbackModel,
  getSystemHealth,
  getAuditLogs,
};
