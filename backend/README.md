# QuantumMed AI – Backend Architecture & Deployment Guide

A Hybrid Quantum-Classical Machine Learning Platform for Multi-Disease Early Detection, Explainability, and Performance Benchmarking.

---

## 1. System Architecture Overview

QuantumMed AI implements a production-grade dual-tier backend architecture:

```
┌────────────────────────────────────────────────────────┐
│               React Frontend Client (3000)             │
└───────────────────────────┬────────────────────────────┘
                            │ Public HTTPS / REST
                            ▼
┌────────────────────────────────────────────────────────┐
│         Main Application API: Node.js / Express (5000)  │
│  - JWT Authentication & RBAC (Admin, Researcher, User) │
│  - Zod Request Validation & Sanitization               │
│  - Privacy Protection (Features Not Stored by Default) │
│  - Rate Limiting (Standard, Prediction, Explanation)   │
│  - Global SHAP In-Memory Caching (node-cache)          │
│  - MongoDB Persistence (Users, Registry, Predictions)  │
└───────────────────────────┬────────────────────────────┘
                            │ Internal HTTP (X-Internal-Token)
                            ▼
┌────────────────────────────────────────────────────────┐
│     ML Inference Microservice: Python FastAPI (8000)   │
│  - Wisconsin Diagnostic Breast Cancer (WDBC) Module    │
│  - Classical ML (Logistic Regression, SVM, RF, XGBoost)│
│  - PyTorch Deep Baseline (Classical DNN)               │
│  - Hybrid Quantum-Classical (Hybrid CQC / PennyLane)   │
│  - Pure Quantum (QSVM, VQC via Qiskit)                 │
│  - SHAP Explainability Engine (KernelExplainer)        │
└────────────────────────────────────────────────────────┘
```

---

## 2. Quick Start (Local Development)

### Prerequisites
- Node.js >= 18.0.0
- Python 3.11 (with virtual environment)
- MongoDB running locally on `mongodb://127.0.0.1:27017` (or MongoDB Atlas URI)

### Step 1: Start MongoDB
```bash
# Using local mongod service or Docker:
docker run -d -p 27017:27017 --name mongo-local mongo:7.0
```

### Step 2: Start Python ML Microservice
```bash
# In backend virtual environment:
cd backend/ml-service
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Step 3: Start Node.js API
```bash
cd backend/node-api
npm install
npm run dev
```

### Step 4: Start React Frontend
```bash
cd frontend
npm install
npm run dev
```

The React frontend runs at `http://localhost:3000` with automated proxying to the Node.js API (`http://127.0.0.1:5000`).

---

## 3. Running Automated Tests

All test suites feature mock fallbacks and offline resilience:

```bash
cd backend/node-api
npm test
```

### Test Coverage (61 tests across 6 test suites)
- `health.test.js` – Health probe, database status, 404 handler
- `auth.test.js` – Registration, bcrypt hashing, JWT issuance, profile retrieval, RBAC
- `disease_models.test.js` – Disease catalog, model checkpoints, paradigm comparison
- `predictions.test.js` – 30-feature WDBC validation, inference orchestration, ephemeral fallback
- `explanations.test.js` – Local waterfall SHAP, global feature ranking, in-memory cache
- `reports.test.js` – Benchmarking summary, paired t-tests, seed runs, held-out evaluation

---

## 4. API Endpoint Reference

### Health & Diagnostics
- `GET /api` – Platform status & metadata
- `GET /api/health` – MongoDB & service health

### Authentication & Users
- `POST /api/auth/register` – Register new account
- `POST /api/auth/login` – Login & receive JWT
- `GET /api/auth/me` – Current authenticated user profile
- `PUT /api/auth/me` – Update user profile

### Disease Catalog
- `GET /api/diseases` – List all disease modules (supports `?status=active`)
- `GET /api/diseases/:slug` – Disease details & required feature schema

### Model Registry
- `GET /api/models` – List verified models (filter by `modelType`, `diseaseSlug`)
- `GET /api/models/:slug` – Model details, metrics, and architecture info
- `GET /api/models/compare` – Cross-paradigm empirical performance summary

### Predictions (Inference)
- `POST /api/predictions` – Submit 30 WDBC features for inference
- `GET /api/predictions/history` – Paginated prediction history
- `GET /api/predictions/:id` – Retrieve specific prediction (owner/admin)
- `DELETE /api/predictions/:id` – Delete prediction record (owner/admin)

### Explainability (SHAP)
- `POST /api/explanations` – Compute instance-level SHAP feature attribution
- `GET /api/explanations/global/:modelSlug` – Retrieve global feature ranking (cached)
- `DELETE /api/explanations/global/cache/:modelSlug` – Invalidate cache (admin only)

### Research & Benchmarking
- `GET /api/reports/benchmarking/summary` – Summary statistics across repeated runs
- `GET /api/reports/benchmarking/paired` – Paired t-test results and p-values
- `GET /api/reports/benchmarking/runs` – Detailed per-seed run histories
- `GET /api/reports/final-evaluation` – Held-out test evaluation with bootstrap CIs
- `POST /api/reports/generate/:predictionId` – Generate research diagnostic report
- `GET /api/reports/:id` – Retrieve saved report by ID

---

## 5. Security Architecture

1. **Defense in Depth**: Node.js is the only public ingress; Python FastAPI accepts traffic only from Node.js with a shared `X-Internal-Token` header.
2. **Privacy by Design**: Raw clinical/morphometric input features are **never stored** in the database. Only prediction outputs, metadata, and timestamps are persisted.
3. **Sensitive Data Redaction**: The logger automatically masks passwords, tokens, and medical feature arrays from all logs.
4. **Adaptive Rate Limiting**:
   - Standard routes: 100 req / 15 min
   - Predictions: 20 req / 15 min (quantum circuit protection)
   - SHAP Explanations: 10 req / 15 min (compute-intensive protection)
   - Admins & Researchers bypass per-IP prediction limiters.
5. **Research Platform Disclaimer**: Attached to every response header (`X-Research-Platform: QuantumMed-AI-Research-Only`) and included in every JSON body payload.

---

## 6. Docker Deployment

Deploy the entire stack with Docker Compose:

```bash
docker compose up -d --build
```

Services:
- `mongodb` (27017)
- `ml-service` (internal network, port 8000)
- `node-api` (external port 5000)
