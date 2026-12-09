const express = require('express');
const diseaseController = require('../controllers/diseaseController');
const { protect, authorize } = require('../middleware/authMiddleware');
const { ROLES } = require('../utils/constants');

const router = express.Router();

/**
 * Public routes
 */
router.get('/', diseaseController.getDiseases);
router.get('/:id', diseaseController.getDisease);

/**
 * Admin protected routes
 */
router.post(
  '/',
  protect,
  authorize(ROLES.ADMIN),
  diseaseController.createDisease
);

module.exports = router;

