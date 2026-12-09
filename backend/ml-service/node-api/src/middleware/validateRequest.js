const { RESEARCH_DISCLAIMER } = require('../utils/constants');

/**
 * Higher-order middleware to validate incoming request data using Zod
 * @param {import('zod').ZodSchema} schema - Zod validation schema
 * @param {'body' | 'query' | 'params'} source - Request attribute to validate
 */
function validateRequest(schema, source = 'body') {
  return (req, res, next) => {
    const result = schema.safeParse(req[source]);

    if (!result.success) {
      const details = result.error.issues.map((issue) => ({
        field: issue.path.join('.'),
        message: issue.message,
      }));

      return res.status(400).json({
        success: false,
        error: {
          code: 'VALIDATION_ERROR',
          message: 'Input validation failed. Please check the provided fields.',
          details,
        },
        disclaimer: RESEARCH_DISCLAIMER,
      });
    }

    // Replace request payload with validated & coerced data
    req[source] = result.data;
    next();
  };
}

module.exports = validateRequest;

