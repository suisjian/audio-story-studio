@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" run.py
) else (
  where python >nul 2>nul
  if errorlevel 1 (
    echo [错误] 没找到 Python。请先安装 Python 3.10+，或按 README 建立 .venv。
    pause
    exit /b 1
  )
  python run.py
)
pause
