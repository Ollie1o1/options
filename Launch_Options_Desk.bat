@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\opt.exe" (
    echo [ERROR] Project virtualenv .venv\Scripts\opt.exe not found in %CD%.
    pause
    exit /b 1
)
echo Starting Options Desk Bloomberg CRT Terminal (.venv Python 3.12)...
".venv\Scripts\opt.exe" web
if errorlevel 1 (
    echo.
    echo Options Desk exited with an error. Press any key to close.
    pause
)
