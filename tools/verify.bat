@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0verify.ps1" %*
if errorlevel 1 (
    echo.
    echo VERIFICATION FAILED!
    pause
    exit /b 1
)
echo.
pause
