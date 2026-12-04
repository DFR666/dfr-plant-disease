@echo off
cd /d %~dp0
set PYTHONUNBUFFERED=1
E:\Anaconda3\envs\plantdisease\python.exe 03_evaluate.py %*
echo.
echo ===== evaluation finished =====
pause
