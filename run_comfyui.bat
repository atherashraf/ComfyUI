@echo off
title ComfyUI - RTX 4070 Laptop 8GB - Flux 2 Optimized

echo ======================================
echo      Activating Virtual Environment
echo ======================================
echo.

call ".venv\Scripts\activate.bat"

if %errorlevel% neq 0 (
    echo Failed to activate .venv!
    pause
    exit /b
)

echo Virtual environment activated!
echo.

echo ======================================
echo       Setting CUDA / VRAM Options
echo ======================================
echo.

REM ---- Use GPU 0
set CUDA_VISIBLE_DEVICES=0

REM ---- Reduce CUDA memory fragmentation
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:32

REM ---- Do not use automatic GPU memory growth
set TORCH_FORCE_GPU_ALLOW_GROWTH=false

REM ---- Prefer FP16
set TORCH_DTYPE=float16

echo CUDA_VISIBLE_DEVICES=%CUDA_VISIBLE_DEVICES%
echo PYTORCH_CUDA_ALLOC_CONF=%PYTORCH_CUDA_ALLOC_CONF%
echo.

echo ======================================
echo    Checking Page File Configuration
echo ======================================
echo.

REM ---- Check if the page file is already set to 32GB (32768 MB)
@REM reg query "HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management" /v PagingFiles 2>nul | findstr /C:"C:\pagefile.sys 32768 32768" >nul

@REM if %errorlevel% equ 0 (
@REM     echo Page file already configured (32 GB). Skipping.
@REM ) else (
@REM     echo Configuring page file for the first time...
@REM     wmic computersystem where name="%computername%" set AutomaticManagedPagefile=False >nul 2>&1
@REM     wmic pagefileset where name="C:\\pagefile.sys" set InitialSize=32768,MaximumSize=32768 >nul 2>&1
@REM     echo.
@REM     echo ==================================================
@REM     echo  Page file updated. A REBOOT is required
@REM     echo  for this change to take effect.
@REM     echo  After rebooting, this message will not appear again.
@REM     echo ==================================================
@REM     echo.
@REM )

echo ======================================
echo       Starting ComfyUI
echo        Flux 2 Optimized for 8GB VRAM
echo ======================================
echo.

REM ---- 8GB VRAM configuration
REM ---- novram = maximum VRAM saving
REM ---- lowvram = aggressive but smarter memory saving than novram
REM ---- cpu-vae = keep VAE on CPU
REM ---- reserve-vram 1.0 = reserve approximately 1GB
REM ---- force-fp16 = use FP16 where supported

@REM python main.py --novram --cpu-vae --reserve-vram 1.0 --force-fp16
python main.py --lowvram --disable-mmap --cpu-vae --reserve-vram 1.0 --force-fp16
echo.

echo ======================================
echo          ComfyUI Has Exited
echo ======================================
echo.

pause