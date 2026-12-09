const path = require('path');
const dotenv = require('dotenv');
const { z } = require('zod');

// Ensure environment variables are loaded from node-api/.env
dotenv.config({ path: path.resolve(__dirname, '../../.env') });

const envSchema = z.object({
  PORT: z.coerce.number().default(5000),
  NODE_ENV: z.enum(['development', 'production', 'test']).default('development'),
  MONGO_URI: z.string().min(1, 'MONGO_URI is required'),
  JWT_SECRET: z.string().min(8, 'JWT_SECRET must be at least 8 characters long'),
  JWT_EXPIRES_IN: z.string().default('7d'),
  ML_SERVICE_URL: z.string().url('ML_SERVICE_URL must be a valid URL').default('http://127.0.0.1:8000'),
  ML_SERVICE_TOKEN: z.string().min(1, 'ML_SERVICE_TOKEN is required'),
  ML_SERVICE_TIMEOUT_MS: z.coerce.number().default(60000),
  CLIENT_URL: z.string().default('http://localhost:3000'),
  RATE_LIMIT_WINDOW_MS: z.coerce.number().default(15 * 60 * 1000),
  RATE_LIMIT_MAX_REQUESTS: z.coerce.number().default(100),
});

const parsed = envSchema.safeParse(process.env);

if (!parsed.success) {
  console.error('❌ Invalid or missing environment configuration:');
  parsed.error.issues.forEach((issue) => {
    console.error(`   - [${issue.path.join('.')}]: ${issue.message}`);
  });
  process.exit(1);
}

module.exports = parsed.data;

