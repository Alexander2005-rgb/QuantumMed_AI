const { z } = require('zod');
const { ROLES } = require('../utils/constants');

const passwordRegex = /^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)/;

const registerSchema = z.object({
  name: z
    .string({ required_error: 'Full name is required.' })
    .trim()
    .min(2, 'Name must be at least 2 characters long.')
    .max(100, 'Name cannot exceed 100 characters.'),
  email: z
    .string({ required_error: 'Email address is required.' })
    .trim()
    .toLowerCase()
    .email('Please provide a valid email address.'),
  password: z
    .string({ required_error: 'Password is required.' })
    .min(8, 'Password must be at least 8 characters long.')
    .max(128, 'Password cannot exceed 128 characters.')
    .regex(
      passwordRegex,
      'Password must contain at least one uppercase letter, one lowercase letter, and one number.'
    ),
  role: z
    .enum([ROLES.USER], {
      errorMap: () => ({
        message: 'Self-registration is restricted to the user role only. Researcher and Admin accounts are pre-configured and cannot be registered.',
      }),
    })
    .default(ROLES.USER),
  institution: z
    .string()
    .trim()
    .max(150, 'Institution name cannot exceed 150 characters.')
    .optional()
    .default(''),
  gender: z
    .enum(['male', 'female', 'other'], {
      errorMap: () => ({ message: 'Gender must be male, female, or other.' }),
    })
    .optional()
    .default('male'),
});

const loginSchema = z.object({
  email: z
    .string({ required_error: 'Email address is required.' })
    .trim()
    .toLowerCase()
    .email('Please provide a valid email address.'),
  password: z
    .string({ required_error: 'Password is required.' })
    .min(1, 'Password cannot be empty.'),
});

const updateProfileSchema = z.object({
  name: z
    .string()
    .trim()
    .min(2, 'Name must be at least 2 characters long.')
    .max(100, 'Name cannot exceed 100 characters.')
    .optional(),
  institution: z
    .string()
    .trim()
    .max(150, 'Institution cannot exceed 150 characters.')
    .optional(),
  gender: z.enum(['male', 'female', 'other']).optional(),
});

module.exports = {
  registerSchema,
  loginSchema,
  updateProfileSchema,
};
