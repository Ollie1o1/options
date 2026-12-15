@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m src.cli.main web %*
    exit /b %errorlevel%
)
if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" -m src.cli.main web %*
    exit /b %errorlevel%
)
echo [ERROR] No working virtual environment found in %CD%.
echo Run: powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
exit /b 1
