@echo off
cd /d "%~dp0"
python "%~dp0启动新版闪现计时器.py"
if errorlevel 1 pause
