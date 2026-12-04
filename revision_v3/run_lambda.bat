@echo off
rem Center Loss weight sweep on the grouped split: lambda 0.01 and 0.001, 3 seeds.
setlocal
set PYTHONUNBUFFERED=1
cd /d %~dp0

for %%w in (0.01 0.001) do (
  for %%s in (42 123 2024) do (
    echo.
    echo ===== centerloss weight %%w seed %%s =====
    E:\Anaconda3\envs\plantdisease\python.exe 02_train.py --model centerloss --center-weight %%w --seed %%s --run-name cl_w%%w_seed%%s
    if errorlevel 1 echo FAILED: weight=%%w seed=%%s
  )
)

echo.
echo ===== lambda sweep finished =====
pause
