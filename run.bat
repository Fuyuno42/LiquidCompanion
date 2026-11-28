@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto missing
set "PYTHONPATH=%CD%\src"
set "OMP_NUM_THREADS=1"
".venv\Scripts\python.exe" -m liquidcompanion %*
if errorlevel 1 goto failed
exit /b 0
:missing
echo Please run install.bat first.
:failed
pause
exit /b 1
