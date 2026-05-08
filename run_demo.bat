@echo off
setlocal enabledelayedexpansion
title ISI Module 10 - Financial Markets Research Agent

REM Run from the script's own directory regardless of where it was launched from
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

echo.
echo ========================================================================
echo  Financial Markets Research Agent
echo  Streamlit Demo - http://localhost:8501
echo ========================================================================
echo.

REM Sanity check: .env must exist
if not exist ".env" (
    echo  ERROR: .env file not found.
    echo.
    echo  Please copy .env.example to .env and fill in your API keys.
    echo  See README.md for setup instructions.
    echo.
    pause
    exit /b 1
)

REM Prefer the local virtual environment if it exists
if exist ".venv\Scripts\python.exe" (
    set "PYTHON=.venv\Scripts\python.exe"
    echo  Using virtual environment: .venv
) else (
    set "PYTHON=python"
    echo  Using system Python ^(no .venv detected - see README for venv setup^)
)

echo.
echo  Starting Streamlit server (allow ~5 seconds to spin up)...
echo  Browser will open automatically when ready.
echo.
echo  To stop the server: press Ctrl+C in this window, then close it.
echo ========================================================================
echo.

REM Open the browser tab after Streamlit has had time to start
start "" /min cmd /c "timeout /t 5 /nobreak >nul && start http://localhost:8501"

REM Run Streamlit in the foreground - logs are visible here, Ctrl+C stops the server
!PYTHON! -m streamlit run app.py --server.headless=true --server.port=8501

REM Pause so the user can see any final messages after Ctrl+C
echo.
pause
