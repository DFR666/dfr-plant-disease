@echo off
rem Launcher: runs run_core.ps1 with preflight, smoke test, logging and progress.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_core.ps1"
echo.
echo ===== launcher finished =====
pause
