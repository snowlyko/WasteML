@echo off
TITLE WasteML - AI Waste Classification System
echo ============================================================
echo Starting AI-Based Waste Classification System...
echo ============================================================
cd /d "%~dp0"

IF EXIST "%~dp0venv\Scripts\python.exe" (
    "%~dp0venv\Scripts\python.exe" -m streamlit run application\app.py
) ELSE IF EXIST "C:\Users\surya\anaconda3\envs\tf210\python.exe" (
    "C:\Users\surya\anaconda3\envs\tf210\python.exe" -m streamlit run application\app.py
) ELSE (
    python -m streamlit run application\app.py
)
pause
