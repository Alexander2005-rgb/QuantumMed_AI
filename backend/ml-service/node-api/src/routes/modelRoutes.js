const express = require('express');
const modelController = require('../controllers/modelController');

const router = express.Router();

/**
 * Public routes
 * Note: /compare must be declared before /:id to prevent route shadowing
 */
router.get('/', modelController.getModels);
router.get('/compare', modelController.compareModels);
router.get('/:id', modelController.getModel);

module.exports = router;

