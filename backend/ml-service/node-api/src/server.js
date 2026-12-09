const app = require('./app');
const env = require('./config/env');
const { connectDB, disconnectDB } = require('./config/database');
const logger = require('./utils/logger');

let server;

async function startServer() {
  try {
    logger.info('========================================================');
    logger.info('  QuantumMed AI – Production Node.js Backend Engine     ');
    logger.info('========================================================');
    logger.info(`Environment: ${env.NODE_ENV}`);
    logger.info(`Node.js Runtime: ${process.version}`);

    // Connect to MongoDB
    await connectDB();

    server = app.listen(env.PORT, () => {
      logger.info(`🚀 QuantumMed API Server running on port ${env.PORT}`);
      logger.info(`📡 Health Endpoint: http://localhost:${env.PORT}/api/health`);
      logger.info(`🔬 Research Platform Disclaimer: ACTIVE`);
      logger.info('========================================================');
    });
  } catch (error) {
    logger.error('Fatal error during server startup:', { message: error.message });
    process.exit(1);
  }
}

// Graceful shutdown handling
async function gracefulShutdown(signal) {
  logger.info(`Received ${signal}. Initiating graceful shutdown...`);

  if (server) {
    server.close(async () => {
      logger.info('HTTP server closed.');
      await disconnectDB();
      logger.info('Process terminated gracefully.');
      process.exit(0);
    });
  } else {
    await disconnectDB();
    process.exit(0);
  }

  // Force exit after 10 seconds if graceful shutdown hangs
  setTimeout(() => {
    logger.error('Graceful shutdown timed out. Forcing process termination.');
    process.exit(1);
  }, 10000).unref();
}

process.on('SIGTERM', () => gracefulShutdown('SIGTERM'));
process.on('SIGINT', () => gracefulShutdown('SIGINT'));

process.on('unhandledRejection', (reason) => {
  logger.error('Unhandled Promise Rejection detected:', {
    reason: reason instanceof Error ? reason.message : reason,
    stack: reason instanceof Error ? reason.stack : undefined,
  });
});

process.on('uncaughtException', (error) => {
  logger.error('Uncaught Exception detected:', {
    message: error.message,
    stack: error.stack,
  });
  gracefulShutdown('UNCAUGHT_EXCEPTION');
});

startServer();

