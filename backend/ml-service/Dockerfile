# Production Dockerfile for Python ML Microservice
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for scientific libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY backend/ml-service/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy microservice application and backend services
COPY backend/ml-service /app/ml-service
COPY backend /app/backend

ENV PYTHONPATH="/app:/app/ml-service"
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

WORKDIR /app/ml-service

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
