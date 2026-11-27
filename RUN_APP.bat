@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo The development environment is missing. Run SETUP_DEV_ENV.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" run_app.py
if errorlevel 1 pause

