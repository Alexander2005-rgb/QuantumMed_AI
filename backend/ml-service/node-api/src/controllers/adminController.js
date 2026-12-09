const adminService = require('../services/adminService');
const { RESEARCH_DISCLAIMER } = require('../utils/constants');
const logger = require('../utils/logger');

/**
 * GET /api/admin/dashboard
 */
async function getDashboard(req, res, next) {
  try {
    const stats = await adminService.getAdminDashboardStats();
    res.status(200).json({
      success: true,
      data: stats,
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

/**
 * GET /api/admin/users
 */
async function getUsers(req, res, next) {
  try {
    const { role, search } = req.query;
    const users = await adminService.listUsers({ role, search });
    res.status(200).json({
      success: true,
      count: users.length,
      data: users,
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

/**
 * PATCH /api/admin/users/:id/role
 */
async function changeUserRole(req, res, next) {
  try {
    const { role } = req.body;
    const user = await adminService.updateUserRole(req.params.id, role, req.user, req);
    res.status(200).json({
      success: true,
      message: `User role successfully updated to '${role}'.`,
      data: user,
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

/**
 * PATCH /api/admin/users/:id/status
 */
async function changeUserStatus(req, res, next) {
  try {
    const { isActive } = req.body;
    const user = await adminService.updateUserStatus(req.params.id, isActive, req.user, req);
    res.status(200).json({
      success: true,
      message: `User status set to ${isActive ? 'Active' : 'Suspended'}.`,
      data: user,
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

/**
 * GET /api/admin/diseases
 */
async function getDiseases(req, res, next) {
  try {
    const diseases = await adminService.listDiseases();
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
 * POST /api/admin/diseases
 */
async function createDisease(req, res, next) {
  try {
    const disease = await adminService.registerDisease(req.body, req.user, req);
    res.status(201).json({
      success: true,
      message: 'Disease module registered successfully.',
      data: disease,
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

/**
 * PATCH /api/admin/diseases/:id
 */
async function updateDiseaseConfig(req, res, next) {
  try {
    const disease = await adminService.updateDisease(req.params.id, req.body, req.user, req);
    res.status(200).json({
      success: true,
      message: 'Disease module configuration updated.',
      data: disease,
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

/**
 * GET /api/admin/models
 */
async function getModels(req, res, next) {
  try {
    const models = await adminService.listModels();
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
 * PATCH /api/admin/models/:id/activate
 */
async function setModelActive(req, res, next) {
  try {
    const { isActive } = req.body;
    const model = await adminService.toggleModelActivation(req.params.id, isActive, req.user, req);
    res.status(200).json({
      success: true,
      message: `Model deployment status updated to ${isActive ? 'Active' : 'Inactive'}.`,
      data: model,
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

/**
 * POST /api/admin/models/:id/rollback
 */
async function rollbackModelVersion(req, res, next) {
  try {
    const { targetVersion } = req.body;
    const model = await adminService.rollbackModel(req.params.id, targetVersion, req.user, req);
    res.status(200).json({
      success: true,
      message: `Model successfully rolled back to version ${targetVersion || '1.0.0'}.`,
      data: model,
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

/**
 * GET /api/admin/system/health
 */
async function getSystemHealth(req, res, next) {
  try {
    const health = await adminService.getSystemHealth();
    res.status(200).json({
      success: true,
      data: health,
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

/**
 * GET /api/admin/audit-logs
 */
async function getAuditLogs(req, res, next) {
  try {
    const logs = adminService.getAuditLogs();
    res.status(200).json({
      success: true,
      count: logs.length,
      data: logs,
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

module.exports = {
  getDashboard,
  getUsers,
  changeUserRole,
  changeUserStatus,
  getDiseases,
  createDisease,
  updateDiseaseConfig,
  getModels,
  setModelActive,
  rollbackModelVersion,
  getSystemHealth,
  getAuditLogs,
};
