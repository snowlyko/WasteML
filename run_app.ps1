# WasteML Portable PowerShell Launcher
Set-Location $PSScriptRoot
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "Starting AI-Based Waste Classification System..." -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan

$VenvPython = Join-Path $PSScriptRoot "venv\Scripts\python.exe"
$CondaPython = "C:\Users\surya\anaconda3\envs\tf210\python.exe"

if (Test-Path $VenvPython) {
    & $VenvPython -m streamlit run application\app.py
} elseif (Test-Path $CondaPython) {
    & $CondaPython -m streamlit run application\app.py
} else {
    python -m streamlit run application\app.py
}
