@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
".venv\Scripts\python.exe" -B server.py patent_filtered_bonsai
pause
