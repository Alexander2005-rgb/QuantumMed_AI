const authService = require('../services/authService');
const { RESEARCH_DISCLAIMER } = require('../utils/constants');

/**
 * @desc    Register a new user
 * @route   POST /api/auth/register
 * @access  Public
 */
async function register(req, res, next) {
  try {
    const { user, token, storageMode } = await authService.registerUser(req.body);

    res.status(201).json({
      success: true,
      message:
        storageMode === 'mongodb'
          ? 'User registered successfully in MongoDB Atlas.'
          : 'User registered in active in-memory session (MongoDB Atlas connection is currently offline).',
      data: {
        user,
        token,
        storageMode: storageMode || 'mongodb',
      },
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

/**
 * @desc    Authenticate user & get session token
 * @route   POST /api/auth/login
 * @access  Public
 */
async function login(req, res, next) {
  try {
    const { user, token } = await authService.loginUser(req.body);

    res.status(200).json({
      success: true,
      message: 'Authentication successful.',
      data: {
        user,
        token,
      },
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

/**
 * @desc    Get current authenticated user profile
 * @route   GET /api/auth/me
 * @access  Private
 */
async function getMe(req, res, next) {
  try {
    const user = await authService.getUserProfile(req.user._id);

    res.status(200).json({
      success: true,
      data: {
        user,
      },
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

/**
 * @desc    Update current user profile
 * @route   PATCH /api/auth/profile
 * @access  Private
 */
async function updateProfile(req, res, next) {
  try {
    const updatedUser = await authService.updateUserProfile(req.user._id, req.body);

    res.status(200).json({
      success: true,
      message: 'Profile updated successfully.',
      data: {
        user: updatedUser,
      },
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

/**
 * @desc    Change current user account password
 * @route   POST /api/auth/change-password
 * @access  Private
 */
async function changePassword(req, res, next) {
  try {
    const result = await authService.changeUserPassword(req.user._id, req.body);

    res.status(200).json({
      success: true,
      message: result.message,
      disclaimer: RESEARCH_DISCLAIMER,
    });
  } catch (error) {
    next(error);
  }
}

module.exports = {
  register,
  login,
  getMe,
  updateProfile,
  changePassword,
};

