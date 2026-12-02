@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set "PY="
for %%V in (.venv venv) do (
    if not defined PY if exist "%%V\Scripts\python.exe" (
        "%%V\Scripts\python.exe" -c "import click" >nul 2>&1 && set "PY=%%V\Scripts\python.exe"
    )
)
if not defined PY (
    echo [ERROR] No working Python environment in %CD%.
    echo This happens on a new computer, or after the folder or its Python was moved.
    echo Set it up or repair it with:
    echo   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
    pause
    exit /b 1
)
echo Starting Options Desk Bloomberg CRT Terminal...
"%PY%" -m src.cli.main web
if errorlevel 1 (
    echo.
    echo Options Desk exited with an error. Press any key to close.
    pause
)
