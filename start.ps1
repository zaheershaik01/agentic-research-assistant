# Start Fieldnote: builds the React UI if needed, then serves UI + API from FastAPI.
# Usage:  .\start.ps1          -> http://127.0.0.1:8000
#         .\start.ps1 -Dev     -> FastAPI on :8000 plus Vite hot reload on http://localhost:5173
param([switch]$Dev)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$python = ".\.venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    Write-Host "Creating .venv and installing backend dependencies..." -ForegroundColor Cyan
    $basePython = "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
    if (Get-Command py -ErrorAction SilentlyContinue) { py -3.13 -m venv .venv }
    elseif (Test-Path $basePython) { & $basePython -m venv .venv }
    else { throw "Python 3.13 not found. Install it with: winget install Python.Python.3.13" }
    & $python -m pip install -r requirements.txt
}

if (-not (Test-Path "frontend\node_modules")) {
    Write-Host "Installing frontend dependencies..." -ForegroundColor Cyan
    npm --prefix frontend install
}

if ($Dev) {
    Start-Process powershell -ArgumentList "-NoExit", "-Command", "npm --prefix '$PSScriptRoot\frontend' run dev"
    Write-Host "UI with hot reload: http://localhost:5173" -ForegroundColor Green
    & $python -m uvicorn app.main:app --reload --reload-dir app
} else {
    Write-Host "Building the React UI..." -ForegroundColor Cyan
    npm --prefix frontend run build
    Write-Host "Open http://127.0.0.1:8000" -ForegroundColor Green
    & $python -m uvicorn app.main:app
}
