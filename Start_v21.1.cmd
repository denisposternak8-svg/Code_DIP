@echo off
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
if not exist "runtime\python\python.exe" (
    echo Extract the runtime and data from the separate portable package first.
    pause
    exit /b 1
)
"runtime\python\python.exe" -B -s "app\external.py" v21.1
pause

