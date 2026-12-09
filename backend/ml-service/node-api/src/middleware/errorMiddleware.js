const env = require('../config/env');
const logger = require('../utils/logger');
const { RESEARCH_DISCLAIMER } = require('../utils/constants');

/**
 * 404 Not Found handler for undefined routes
 */
function notFoundHandler(req, res, next) {
  res.status(404).json({
    success: false,
    error: {
      code: 'ROUTE_NOT_FOUND',
      message: `The requested endpoint '${req.method} ${req.originalUrl}' does not exist on this server.`,
    },
    disclaimer: RESEARCH_DISCLAIMER,
  });
}

/**
 * Centralized application error handling middleware
 */
function errorHandler(err, req, res, next) {
  let statusCode = err.statusCode || res.statusCode;
  if (!statusCode || statusCode < 400) {
    statusCode = 500;
  }

  let errorCode = err.code || 'INTERNAL_SERVER_ERROR';
  let message = err.message || 'An unexpected internal server error occurred.';
  let details = err.details || null;

  // Handle Mongoose Bad ObjectId (CastError)
  if (err.name === 'CastError') {
    statusCode = 400;
    errorCode = 'INVALID_RESOURCE_IDENTIFIER';
    message = `Invalid resource identifier format for '${err.path}'.`;
  }

  // Handle Mongoose Validation Error
  if (err.name === 'ValidationError') {
    statusCode = 400;
    errorCode = 'VALIDATION_ERROR';
    message = 'Data validation failed on required fields.';
    details = Object.values(err.errors).map((e) => ({
      field: e.path,
      message: e.message,
    }));
  }

  // Handle Mongoose Duplicate Key Error
  if (err.code === 11000) {
    statusCode = 409;
    errorCode = 'RESOURCE_CONFLICT';
    const field = Object.keys(err.keyValue || {})[0] || 'field';
    message = `A resource with this '${field}' already exists.`;
  }

  // Handle JSON Syntax Error in request body
  if (err instanceof SyntaxError && err.status === 400 && 'body' in err) {
    statusCode = 400;
    errorCode = 'MALFORMED_JSON_PAYLOAD';
    message = 'Malformed JSON format in request body. Please verify syntax.';
  }

  // Log error safely without logging sensitive payloads
  logger.error(`${req.method} ${req.originalUrl} - ${statusCode} - ${message}`, {
    errorCode,
    path: req.originalUrl,
    method: req.method,
  });

  const response = {
    success: false,
    error: {
      code: errorCode,
      message,
      ...(details && { details }),
      ...(env.NODE_ENV !== 'production' && { stack: err.stack }),
    },
    disclaimer: RESEARCH_DISCLAIMER,
  };

  res.status(statusCode).json(response);
}

module.exports = {
  notFoundHandler,
  errorHandler,
};

