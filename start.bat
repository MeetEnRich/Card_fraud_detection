@echo off
echo ===================================================
echo Starting ThreatStream Fraud Detection Dashboard
echo ===================================================

REM Check if virtual environment exists
IF NOT EXIST "venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found. Please run setup.bat first!
    pause
    exit /b
)

echo [INFO] Activating virtual environment...
call venv\Scripts\activate.bat

echo [INFO] Launching Streamlit Dashboard...
streamlit run app.py
