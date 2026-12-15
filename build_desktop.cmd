@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv not found. See README.md setup first.
  exit /b 1
)
echo Building AudioStoryStudioDesktop.exe ...
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean AudioStoryStudioDesktop.spec
if errorlevel 1 goto fail
copy /Y "dist\AudioStoryStudioDesktop.exe" "AudioStoryStudioDesktop.exe" >nul
echo Built: AudioStoryStudioDesktop.exe
exit /b 0
:fail
echo Build failed. See output above.
exit /b 1
