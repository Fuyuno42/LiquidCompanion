@echo off
setlocal
cd /d "%~dp0"
call rollback.bat --version v0.6.1 %*
exit /b %errorlevel%
