# QuantumMed AI PowerShell All-in-One Launcher
$rootDir = $PSScriptRoot

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  Launching QuantumMed AI Hybrid Platform Stack" -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan

# 1. Start Python FastAPI ML Microservice
Write-Host "[1/3] Starting Python ML Microservice (Port 8000)..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$rootDir\backend\ml-service'; `$env:PYTHONPATH='$rootDir;$rootDir\backend\ml-service'; & '..\venv\Scripts\python.exe' -m uvicorn app.main:app --host 127.0.0.1 --port 8000"

Start-Sleep -Seconds 3

# 2. Start Node.js API
Write-Host "[2/3] Starting Node.js API Server (Port 5000)..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$rootDir\backend\ml-service\node-api'; node src/server.js"

Start-Sleep -Seconds 2

# 3. Start React Frontend
Write-Host "[3/3] Starting React Vite Frontend Client (Port 3000)..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$rootDir\frontend'; npm.cmd run dev"

Write-Host ""
Write-Host "All services active!" -ForegroundColor Green
Write-Host "Frontend:        http://127.0.0.1:3000" -ForegroundColor White
Write-Host "Node.js API:     http://127.0.0.1:5000" -ForegroundColor White
Write-Host "ML Microservice: http://127.0.0.1:8000" -ForegroundColor White
