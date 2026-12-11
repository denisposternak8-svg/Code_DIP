@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-Demo.ps1" -WithModel
if errorlevel 1 pause
