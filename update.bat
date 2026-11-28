@echo off
setlocal
cd /d "%~dp0"
call rollback.bat --version v0.6.0 %*
exit /b %errorlevel%
