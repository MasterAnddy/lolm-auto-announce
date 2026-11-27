@echo off
cd /d "%~dp0"
set "PY312="
py -3.12 -c "import sys;print(sys.executable)" > "%TEMP%\hero_ocr_python.txt" 2>nul
if not errorlevel 1 set /p PY312=<"%TEMP%\hero_ocr_python.txt"
if not defined PY312 if exist "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" set "PY312=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not defined PY312 (
    echo 需要先安装 64 位 Python 3.12。
    pause
    exit /b 1
)
"%PY312%" -m venv .ocr_env
.ocr_env\Scripts\python.exe -m pip install --upgrade pip
.ocr_env\Scripts\python.exe -m pip install -r requirements-video.txt
echo 截图和视频的召唤师技能识别环境安装完成。
pause
