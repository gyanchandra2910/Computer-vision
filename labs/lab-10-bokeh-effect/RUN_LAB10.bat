@echo off
setlocal
cd /d "%~dp0"
title Lab 10 - Bokeh Effect Tool
set "GRADIO_ANALYTICS_ENABLED=False"
echo Lab 10 - Bokeh Effect Tool

echo Checking Python...
if exist ".venv\Scripts\python.exe" goto check_dependencies
py -3.12 -c "import sys; sys.exit(not ((3,10) <= sys.version_info[:2] < (3,14)))" >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=py -3.12"
    goto create_environment
)
py -3 -c "import sys; sys.exit(not ((3,10) <= sys.version_info[:2] < (3,14)))" >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=py -3"
    goto create_environment
)
python -c "import sys; sys.exit(not ((3,10) <= sys.version_info[:2] < (3,14)))" >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=python"
    goto create_environment
)
echo Python 3.10 to 3.13 was not found. Python 3.12 is recommended.
echo Install Python with the Add Python to PATH option, then run this file again.
pause
exit /b 1

:create_environment
%PYTHON_CMD% -m venv .venv
if errorlevel 1 goto setup_failed

:check_dependencies
".venv\Scripts\python.exe" -c "import cv2,gradio,numpy,PIL,matplotlib; assert cv2.__version__=='4.11.0' and gradio.__version__=='5.49.1'; assert hasattr(cv2,'ximgproc')" >nul 2>&1
if not errorlevel 1 goto run_application
echo Installing dependencies. Internet is required on the first run.
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto setup_failed

:run_application
echo Opening the web application. Keep this window open.
echo If the browser does not open, use the local URL printed below.
echo Press Ctrl+C to stop the application.
".venv\Scripts\python.exe" app.py
if errorlevel 1 (
    echo The application stopped with an error. See the message above.
    pause
    exit /b 1
)
exit /b 0

:setup_failed
echo Setup failed. Check the error above and your internet connection.
pause
exit /b 1
