const express = require('express');
const authController = require('../controllers/authController');
const { protect } = require('../middleware/authMiddleware');
const validateRequest = require('../middleware/validateRequest');
const { authLimiter } = require('../middleware/rateLimiter');
const {
  registerSchema,
  loginSchema,
  updateProfileSchema,
  changePasswordSchema,
} = require('../validators/authValidators');

const router = express.Router();

/**
 * Public authentication endpoints (with strict rate limiting & Zod validation)
 */
router.post(
  '/register',
  authLimiter,
  validateRequest(registerSchema),
  authController.register
);

router.post(
  '/login',
  authLimiter,
  validateRequest(loginSchema),
  authController.login
);

/**
 * Protected user profile endpoints
 */
router.get('/me', protect, authController.getMe);

router.patch(
  '/profile',
  protect,
  validateRequest(updateProfileSchema),
  authController.updateProfile
);

router.post(
  '/change-password',
  protect,
  authLimiter,
  validateRequest(changePasswordSchema),
  authController.changePassword
);

module.exports = router;

