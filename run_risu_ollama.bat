@echo off
title RisuAI + Ollama Launcher
color 0A

:: CONFIGURATION - CHANGE THESE PATHS
set RISU_PATH=D:\DevProjects\PhotoAI\ComfyUI\RisuAI
set OLLAMA_MODEL=llama3.1:8b

echo ========================================
echo     RisuAI + Ollama Launcher v1.0
echo ========================================
echo.

:: Check if Ollama is installed
echo [CHECK] Verifying Ollama installation...
where ollama >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Ollama not found in PATH!
    echo Please install Ollama from https://ollama.com
    pause
    exit /b 1
)
echo [OK] Ollama found.
echo.

:: Start Ollama server
echo [1/3] Starting Ollama server...
start "Ollama Server" /MIN ollama serve
if %errorlevel% neq 0 (
    echo [WARNING] Could not start Ollama server - might already be running
)
timeout /t 2 /nobreak > nul
echo [OK] Ollama server running.
echo.

:: Load the model
echo [2/3] Loading model: %OLLAMA_MODEL%
echo This may take a moment on first run...
start "Ollama Model" /MIN ollama run %OLLAMA_MODEL%
timeout /t 3 /nobreak > nul
echo [OK] Model loading started.
echo.

:: Check if RisuAI folder exists
echo [3/3] Starting RisuAI...
if not exist "%RISU_PATH%" (
    echo [ERROR] RisuAI folder not found at: %RISU_PATH%
    echo Please update the RISU_PATH variable in this script.
    pause
    exit /b 1
)

:: Navigate and start RisuAI
cd /d "%RISU_PATH%"
if %errorlevel% neq 0 (
    echo [ERROR] Cannot access RisuAI folder!
    pause
    exit /b 1
)

:: Start RisuAI development server
start "RisuAI Server" /MIN cmd /c "npm run dev"
timeout /t 5 /nobreak > nul
echo [OK] RisuAI starting...
echo.

:: Open browser automatically
echo [BONUS] Opening browser...
timeout /t 2 /nobreak > nul
start http://localhost:5173

echo.
echo ========================================
echo    ALL SYSTEMS ONLINE!
echo ========================================
echo.
echo  Ollama: Running in background
echo  Model:  %OLLAMA_MODEL%
echo  RisuAI: http://localhost:5173
echo.
echo  TIP: To stop everything, close this window
echo       Or press Ctrl+C in the RisuAI terminal.
echo ========================================
echo.

:: Keep window open with status
:loop
timeout /t 10 /nobreak > nul
goto loop