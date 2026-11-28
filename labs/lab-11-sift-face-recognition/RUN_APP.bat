@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHON_CMD="
set "CHECK_ONLY="
if /i "%~1"=="--check" set "CHECK_ONLY=1"
title Lab 11 - SIFT Face Recognition

echo Lab 11 - SIFT Face Recognition
echo Project: %CD%
echo.
if not exist "app.py" goto incomplete_project
if not exist "requirements.txt" goto incomplete_project

rem Reuse only a working native Windows environment, including Tcl/Tk.
if not exist ".venv\Scripts\python.exe" goto find_python
call :try_python ".venv\Scripts\python.exe"
if defined PYTHON_CMD goto check_dependencies
echo The old .venv is unavailable or incompatible. Creating a fresh environment.

:find_python
rem The launcher and PATH can miss unregistered or uv-managed installations.
for %%V in (3.12 3.13 3.11 3.10) do call :try_python py -%%V
for %%V in (312 313 311 310) do call :try_python "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe"
for %%V in (3.12 3.13 3.11 3.10) do (
    call :try_python "%USERPROFILE%\.local\bin\python%%V.exe"
    call :try_python "%APPDATA%\uv\python\cpython-%%V-windows-x86_64-none\python.exe"
)
call :try_python py -3
call :try_python python
call :try_python python3
if not defined PYTHON_CMD goto python_missing

rem Preserve a broken environment instead of overwriting its contents.
if exist ".venv" (
    ren ".venv" ".venv.backup-%RANDOM%-%RANDOM%"
    if errorlevel 1 goto setup_failed
)
echo Creating local .venv using %PYTHON_CMD% ...
%PYTHON_CMD% -I -m venv ".venv"
if errorlevel 1 goto setup_failed

:check_dependencies
echo Using the project's .venv:
".venv\Scripts\python.exe" -I -c "import sys; print(sys.executable); print('Python ' + sys.version.split()[0])"
if errorlevel 1 goto setup_failed
".venv\Scripts\python.exe" -I -c "import cv2,numpy,PIL; from importlib.metadata import version; assert version('opencv-python-headless')=='4.11.0.86'; assert cv2.__version__=='4.11.0'; assert (1,26) <= tuple(map(int,numpy.__version__.split('.')[:2])) < (3,0); assert 10 <= int(PIL.__version__.split('.')[0]) < 13; assert hasattr(cv2,'SIFT_create') and hasattr(cv2,'FaceDetectorYN_create')" >nul 2>&1
if not errorlevel 1 goto ready
echo Installing dependencies into .venv...
".venv\Scripts\python.exe" -I -m pip --version >nul 2>&1
if not errorlevel 1 goto install_dependencies
".venv\Scripts\python.exe" -I -m ensurepip --upgrade
if errorlevel 1 goto setup_failed

:install_dependencies
if not exist ".runtime\wheels\*.whl" goto download_dependencies
echo Trying the locally cached packages first...
".venv\Scripts\python.exe" -I -m pip install --disable-pip-version-check --no-index --find-links ".runtime\wheels" -r "requirements.txt"
if not errorlevel 1 goto ready

:download_dependencies
echo Downloading missing dependencies. Internet is needed for this setup only.
".venv\Scripts\python.exe" -I -m pip install --disable-pip-version-check --only-binary=:all: --cache-dir ".runtime\pip-cache" -r "requirements.txt"
if errorlevel 1 goto setup_failed

:ready
if defined CHECK_ONLY goto check_app
echo.
echo Opening the desktop application with the local face dataset...
".venv\Scripts\python.exe" app.py
if errorlevel 1 goto app_failed
exit /b 0

:check_app
echo Checking the desktop window, trained model and dataset...
".venv\Scripts\python.exe" -c "import app; root=app.tk.Tk(); root.withdraw(); instance=app.FaceRecognitionApp(root); root.update(); print(instance.dataset_status.get()); print('PASS: GUI, model and dataset loaded successfully.'); instance.close()"
if errorlevel 1 goto app_failed
exit /b 0

:try_python
if defined PYTHON_CMD exit /b 0
%* -I -c "import sys,sysconfig,tkinter,venv; assert sys.platform=='win32' and sysconfig.get_platform() in ('win-amd64','win32','win-arm64'); assert (3,10) <= sys.version_info[:2] < (3,14); root=tkinter.Tk(); root.withdraw(); root.destroy()" >nul 2>&1
if errorlevel 1 exit /b 1
set "PYTHON_CMD=%*"
exit /b 0

:python_missing
echo No compatible Windows Python with Tcl/Tk was found.
echo Install Python 3.10-3.13 from https://www.python.org/downloads/windows/
echo Include Tcl/Tk and pip, then double-click RUN_APP.bat again.
echo MSYS/MinGW Python is not suitable for this Windows application.
goto failed

:incomplete_project
echo Restore the Lab 11 files from the repository and retry.
goto failed

:setup_failed
echo Setup failed. Check the error above and your internet connection.
goto failed

:app_failed
echo Application stopped with an error. Read the message above.

:failed
if not defined CHECK_ONLY pause
exit /b 1
