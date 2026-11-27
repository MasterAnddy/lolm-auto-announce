@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo The development environment is missing. Run SETUP_DEV_ENV.bat first.
    pause
    exit /b 1
)
set "QT_QPA_PLATFORM=offscreen"
".venv\Scripts\python.exe" -m unittest discover -s tests -q
if errorlevel 1 (
    echo.
    echo Tests failed.
    pause
    exit /b 1
)
echo.
echo All tests passed.
pause

