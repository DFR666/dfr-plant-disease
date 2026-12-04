@echo off
rem Launcher: runs run_extra.ps1 with preflight, smoke test, logging and progress.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_extra.ps1"
echo.
echo ===== launcher finished =====
pause
