@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
if not exist ".venv\Scripts\python.exe" goto nopython
echo Starting Audio Story Studio ...
echo.
echo   Open in browser: http://127.0.0.1:8787
echo   Press Ctrl+C to stop.
echo.
".venv\Scripts\python.exe" run.py
goto end

:nopython
where python >nul 2>nul
if errorlevel 1 goto nopython2
python run.py
goto end

:nopython2
echo [ERROR] Python not found. Run the setup described in README.md.
pause
exit /b 1

:end
pause
