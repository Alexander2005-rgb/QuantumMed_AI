@echo off
title QuantumMed AI Launcher
echo ========================================================
echo   Launching QuantumMed AI Multi-Service Stack
echo ========================================================
echo.

echo 1. Starting Python ML Inference Microservice (Port 8000)...
start "QuantumMed - Python ML Service (8000)" cmd /k "cd /d "%~dp0backend\ml-service" && set PYTHONPATH=%~dp0;%~dp0backend\ml-service && ..\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000"

timeout /t 3 /nobreak >nul

echo 2. Starting Node.js Public API Server (Port 5000)...
start "QuantumMed - Node.js API (5000)" cmd /k "cd /d "%~dp0backend\ml-service\node-api" && node src/server.js"

timeout /t 2 /nobreak >nul

echo 3. Starting React Vite Frontend Client (Port 3000)...
start "QuantumMed - React Frontend (3000)" cmd /k "cd /d "%~dp0frontend" && npm run dev"

echo.
echo ========================================================
echo   All 3 services launched!
echo   Frontend: http://127.0.0.1:3000
echo   Node API: http://127.0.0.1:5000
echo   ML Microservice: http://127.0.0.1:8000
echo ========================================================
timeout /t 5
