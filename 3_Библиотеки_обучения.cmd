@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_training.ps1"
pause
