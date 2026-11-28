@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0dist.ps1" %*
if errorlevel 1 (
    echo.
    echo DISTRIBUTION BUILD FAILED!
    pause
    exit /b 1
)
echo.
pause
