@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0prepare.ps1"
pause
