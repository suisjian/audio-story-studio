@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv not found. See README.md setup first.
  exit /b 1
)
echo Building AudioStoryStudio.exe ...
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean AudioStoryStudio.spec
if errorlevel 1 goto fail
copy /Y "dist\AudioStoryStudio.exe" "AudioStoryStudio.exe" >nul
echo Built: AudioStoryStudio.exe
exit /b 0
:fail
echo Build failed. See output above.
exit /b 1
