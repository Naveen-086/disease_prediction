# ============================================================
# AI Medical Diagnosis System - College Review Demo Launcher
# ============================================================
# Run this script to start both demo applications:
#   1. Main Disease Prediction App  -> http://localhost:8501
#   2. Federated Learning Dashboard -> http://localhost:8502
# ============================================================

$venv = "$PSScriptRoot\.venv\Scripts\python.exe"
$streamlit = "$PSScriptRoot\.venv\Scripts\streamlit.exe"
$backend = "$PSScriptRoot\backend"

Write-Host ""
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host "  AI Medical Diagnosis System - DEMO LAUNCHER" -ForegroundColor Cyan
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host ""

# Check venv exists
if (-not (Test-Path $venv)) {
    Write-Host "ERROR: Virtual environment not found at $venv" -ForegroundColor Red
    Write-Host "Please run: python -m venv .venv && .venv\Scripts\pip install -r backend\requirements.txt" -ForegroundColor Yellow
    exit 1
}

Write-Host "Starting App 1: Disease Prediction System..." -ForegroundColor Green
Write-Host "  URL: http://localhost:8501" -ForegroundColor Yellow
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$backend'; Write-Host 'Starting Disease Prediction App...' -ForegroundColor Green; & '$streamlit' run app.py --server.port 8501 --server.headless false"
)

Start-Sleep -Seconds 3

Write-Host ""
Write-Host "Starting App 2: Federated Learning Dashboard..." -ForegroundColor Green
Write-Host "  URL: http://localhost:8502" -ForegroundColor Yellow
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$backend\FL'; Write-Host 'Starting Federated Learning Dashboard...' -ForegroundColor Green; & '$streamlit' run fl_dashboard.py --server.port 8502 --server.headless false"
)

Start-Sleep -Seconds 4

Write-Host ""
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host "  BOTH APPS STARTED!" -ForegroundColor Green
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "  App 1 - Disease Prediction:     http://localhost:8501" -ForegroundColor Yellow
Write-Host "  App 2 - Federated Learning:     http://localhost:8502" -ForegroundColor Yellow
Write-Host ""
Write-Host "  Opening browsers..." -ForegroundColor White
Start-Sleep -Seconds 2

Start-Process "http://localhost:8501"
Start-Sleep -Seconds 1
Start-Process "http://localhost:8502"

Write-Host ""
Write-Host "  Press any key to close this window (apps will keep running)" -ForegroundColor Gray
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
