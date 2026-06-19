# Local AI Mail Assistant - Start (Windows / PowerShell)
$ErrorActionPreference = "Stop"
$backend = Join-Path $PSScriptRoot "backend"
$py = Join-Path $backend ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "Erstinstallation: venv + Abhaengigkeiten ..." -ForegroundColor Cyan
    python -m venv (Join-Path $backend ".venv")
    & $py -m pip install -r (Join-Path $backend "requirements.txt")
}
Write-Host "Start auf http://127.0.0.1:8000/" -ForegroundColor Green
Push-Location $backend
try { & $py -m uvicorn app:app --host 127.0.0.1 --port 8000 } finally { Pop-Location }
