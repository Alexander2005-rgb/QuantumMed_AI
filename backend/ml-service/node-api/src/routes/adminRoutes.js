const express = require('express');
const router = express.Router();
const { protect, authorize } = require('../middleware/authMiddleware');
const { ROLES } = require('../utils/constants');
const {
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
} = require('../controllers/adminController');

// All /api/admin/* endpoints require authentication and explicit Admin role authorization
router.use(protect, authorize(ROLES.ADMIN));

// 1. Dashboard statistics
router.get('/dashboard', getDashboard);

// 2. User & Researcher management
router.get('/users', getUsers);
router.patch('/users/:id/role', changeUserRole);
router.patch('/users/:id/status', changeUserStatus);

// 3. Disease module management
router.get('/diseases', getDiseases);
router.post('/diseases', createDisease);
router.patch('/diseases/:id', updateDiseaseConfig);

// 4. ML Model deployment & rollback
router.get('/models', getModels);
router.patch('/models/:id/activate', setModelActive);
router.post('/models/:id/rollback', rollbackModelVersion);

// 5. System Health Monitoring
router.get('/system/health', getSystemHealth);

// 6. Security Audit Logs
router.get('/audit-logs', getAuditLogs);

module.exports = router;
