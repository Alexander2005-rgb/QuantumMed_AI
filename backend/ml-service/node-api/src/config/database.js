const dns = require('dns');
const mongoose = require('mongoose');
const env = require('./env');
const logger = require('../utils/logger');

// On Windows, local router DNS often refuses SRV queries for MongoDB Atlas (querySrv ECONNREFUSED).
// Configure public reliable DNS resolvers (Google & Cloudflare) for SRV lookups.
try {
  dns.setServers(['8.8.8.8', '1.1.1.1']);
} catch (dnsErr) {
  // Fall back to system resolver if custom servers not permitted
}

const MONGO_OPTIONS = {
  maxPoolSize: 10,
  serverSelectionTimeoutMS: 5000,
  socketTimeoutMS: 45000,
  autoIndex: env.NODE_ENV !== 'production',
};

// Set mongoose debug mode in development if desired
if (env.NODE_ENV === 'development') {
  mongoose.set('debug', false);
}

// Connection state listeners
mongoose.connection.on('connected', () => {
  logger.info(`MongoDB connected successfully to host: ${mongoose.connection.host}`);
});

mongoose.connection.on('error', (err) => {
  logger.error('MongoDB connection error occurred:', { message: err.message });
});

mongoose.connection.on('disconnected', () => {
  logger.warn('MongoDB connection disconnected');
});

/**
 * Connect to MongoDB with connection pooling
 */
async function connectDB() {
  try {
    logger.info(`Attempting MongoDB connection to: ${env.MONGO_URI.replace(/:\/\/.*@/, '://<credentials>@')}`);
    await mongoose.connect(env.MONGO_URI, MONGO_OPTIONS);
    return mongoose.connection;
  } catch (error) {
    logger.error('Failed to establish MongoDB connection on startup:', {
      error: error.message,
    });
    // Return null instead of terminating so developers can inspect health check and fix MONGO_URI
    return null;
  }
}

/**
 * Disconnect MongoDB cleanly
 */
async function disconnectDB() {
  if (mongoose.connection.readyState !== 0) {
    await mongoose.disconnect();
    logger.info('MongoDB disconnected cleanly');
  }
}

/**
 * Get MongoDB connection status and diagnostic metrics for health checks
 */
async function getDBStatus() {
  const states = {
    0: 'disconnected',
    1: 'connected',
    2: 'connecting',
    3: 'disconnecting',
  };

  const state = states[mongoose.connection.readyState] || 'unknown';
  let latencyMs = null;

  if (mongoose.connection.readyState === 1 && mongoose.connection.db) {
    const start = Date.now();
    try {
      await mongoose.connection.db.admin().ping();
      latencyMs = Date.now() - start;
    } catch {
      latencyMs = -1;
    }
  }

  return {
    state,
    connected: mongoose.connection.readyState === 1,
    latencyMs,
    host: mongoose.connection.host || null,
    databaseName: mongoose.connection.name || null,
  };
}

module.exports = {
  connectDB,
  disconnectDB,
  getDBStatus,
  connection: mongoose.connection,
};

