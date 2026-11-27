@echo off
setlocal
cd /d "%~dp0"

echo [1/6] Checking Python 3.12...
py -3.12 -c "import sys; assert sys.version_info[:2] == (3, 12); print(sys.executable)"
if errorlevel 1 goto :python_error

echo [2/6] Creating the main virtual environment...
if not exist ".venv\Scripts\python.exe" py -3.12 -m venv .venv
if errorlevel 1 goto :failed

echo [3/6] Installing main application dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :failed

echo [4/6] Creating the isolated PaddleOCR environment...
if not exist ".ocr_env\Scripts\python.exe" py -3.12 -m venv .ocr_env
if errorlevel 1 goto :failed

echo [5/6] Installing PaddleOCR dependencies...
".ocr_env\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :failed
".ocr_env\Scripts\python.exe" -m pip install -r requirements-video.txt
if errorlevel 1 goto :failed

echo [6/6] Running an import smoke test...
".venv\Scripts\python.exe" -c "import app, discord_stream, discord_voice, stage_classifier; print('imports ok')"
if errorlevel 1 goto :failed

echo.
echo Setup completed successfully.
echo Run RUN_TESTS.bat, then RUN_APP.bat.
pause
exit /b 0

:python_error
echo.
echo Python 3.12 x64 was not found. Install it and run this file again.
pause
exit /b 1

:failed
echo.
echo Setup failed. Review the error above, fix the network or Python issue, and retry.
pause
exit /b 1

