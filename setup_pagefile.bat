@echo off
title Page File Setup for PhotoAI - Run Once

REM ---- Auto-elevate
net session >nul 2>&1
if %errorlevel% neq 0 (
    echo Requesting Administrator privileges...
    powershell start -verb runas '%0' %*
    exit /b
)

echo ==========================================
echo  Setting Up Page File for AI Workloads
echo ==========================================
echo.

REM ---- Disable automatic management
wmic computersystem where name="%computername%" set AutomaticManagedPagefile=False

REM ---- Remove any existing custom page files
for /f "skip=1" %%a in ('wmic pagefileset get name ^| findstr /i ":"') do (
    wmic pagefileset where "name='%%a'" delete
)

REM ---- Create new page file on C: drive
wmic pagefileset create name="C:\\pagefile.sys",InitialSize=32768,MaximumSize=65536

if %errorlevel% equ 0 (
    echo.
    echo ✅ Page file successfully set to 32GB - 64GB
    echo.
    echo ==========================================
    echo  RESTART YOUR COMPUTER NOW
    echo ==========================================
    echo.
    echo Changes will only take effect after restart.
    echo.
    choice /C RN /M "Restart now (R) or restart later (N)"
    if errorlevel 2 goto :END
    if errorlevel 1 shutdown /r /t 10 /c "Restarting to apply page file changes..."
) else (
    echo.
    echo ❌ Failed to configure page file
    echo You may need to manually configure it:
    echo 1. Right-click "This PC" ^> Properties
    echo 2. Advanced System Settings ^> Performance ^> Advanced
    echo 3. Virtual Memory ^> Change
    echo 4. Set Initial: 32768 MB, Maximum: 65536 MB
)

:END
echo.
pause