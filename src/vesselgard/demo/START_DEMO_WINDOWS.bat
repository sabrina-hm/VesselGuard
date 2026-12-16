@echo off
rem VesselGard demo for Windows: double-click this file.
rem The first start installs everything (10 to 20 minutes, needs internet). Later starts work offline.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo First start: installing the demo. This takes 10 to 20 minutes. Keep this window open.
    py -3 -m venv .venv 2>nul
    if not exist ".venv\Scripts\python.exe" python -m venv .venv
    if not exist ".venv\Scripts\python.exe" (
        echo.
        echo Python was not found. Install Python 3.12 from https://www.python.org/downloads/
        echo and tick "Add python.exe to PATH" during the installation. Then start this file again.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -c "import sys; sys.exit(sys.version_info < (3, 10))"
    if errorlevel 1 (
        echo.
        echo Your Python is too old. Install Python 3.12 from https://www.python.org/downloads/ and start again.
        rmdir /s /q .venv
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo The installation failed. Check the internet connection and start this file again.
        rmdir /s /q .venv
        pause
        exit /b 1
    )
)
echo Starting the demo. Your browser opens by itself in about one minute.
".venv\Scripts\python.exe" app.py %*
pause
