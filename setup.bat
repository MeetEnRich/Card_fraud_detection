@echo off
echo ===================================================
echo ThreatStream: Fraud Detection System Setup
echo ===================================================

REM Check if Python is installed
python --version >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python is not installed or not in PATH.
    pause
    exit /b
)

REM Check if virtual environment exists
IF NOT EXIST "venv\Scripts\activate.bat" (
    echo [INFO] Creating virtual environment (venv)...
    python -m venv venv
) ELSE (
    echo [INFO] Virtual environment already exists. Skipping creation.
)

echo [INFO] Activating virtual environment and verifying dependencies...
call venv\Scripts\activate.bat

echo [INFO] Upgrading pip...
python -m pip install --upgrade pip

echo [INFO] Installing required packages from requirements.txt...
pip install -r requirements.txt

echo ===================================================
echo Setup Complete! You can now run start.bat
echo ===================================================
pause
