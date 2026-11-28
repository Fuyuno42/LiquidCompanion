@echo off
setlocal
cd /d "%~dp0"
py -3.11 -m venv .venv || goto failed
".venv\Scripts\python.exe" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 || goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
".venv\Scripts\python.exe" -c "import cv2, mss, torch, PySide6, win32crypt; assert torch.version.cuda is None" || goto failed
echo Installed. Start LiquidCompanion with run.bat.
pause
exit /b 0
:failed
echo Installation failed. Check Python 3.11 x64 and network access.
pause
exit /b 1
