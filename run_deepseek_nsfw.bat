@echo off
REM If we're not already in a new window, relaunch in one
if "%~1" neq "newindow" (
    start "DeepSeek NSFW RP - Ollama" cmd /k "%~f0" newindow
    exit /b
)

title DeepSeek NSFW RP - Ollama
echo ============================================
echo   Starting DeepSeek-R1 NSFW RP Model
echo ============================================
echo.
echo If this is your first run, the model will
echo download (several GB). Please be patient.
echo.
echo Type /bye to exit the chat.
echo.
pause

ollama run hf.co/Ransss/Deepseek-R1-Distill-NSFW-RP-vRedux-Q8_0-GGUF

echo.
echo ============================================
echo   Session ended. Press any key to close.
echo ============================================
pause > nul