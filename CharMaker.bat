@echo off
cd /d "%~dp0"
where pythonw >nul 2>nul
if errorlevel 1 (
    python charmaker_gui.py %*
) else (
    start "" pythonw charmaker_gui.py %*
)
