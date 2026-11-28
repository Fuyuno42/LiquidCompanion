@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto missing
".venv\Scripts\python.exe" scripts\release_tools.py %*
if errorlevel 1 goto failed
pause
exit /b 0
:missing
echo Run install.bat first. Git for Windows is also required.
:failed
pause
exit /b 1
