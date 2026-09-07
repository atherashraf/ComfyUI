@echo off
title ComfyUI - RTX 4070 Laptop (8GB VRAM) - Flux2 Compatible

echo ======================================
echo   Activating Virtual Environment
echo ======================================
echo.

REM ---- Activate virtual environment
call ".venv\Scripts\activate.bat"

if %errorlevel% neq 0 (
    echo ❌ Failed to activate .venv!
    pause
    exit /b
)

echo ✅ Virtual environment activated!
echo.

echo ======================================
echo     Setting CUDA / VRAM Options
echo ======================================
echo.

REM ---- Force single GPU
set CUDA_VISIBLE_DEVICES=0

REM ---- CRITICAL: Aggressive memory management for Flux2
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:32

REM ---- Disable memory growth (causes fragmentation with Flux2)
set TORCH_FORCE_GPU_ALLOW_GROWTH=false

REM ---- Force FP16 for all operations
set TORCH_DTYPE=float16

echo ======================================
echo       Starting ComfyUI
echo ======================================
echo.

REM ---- MOST AGGRESSIVE SETUP FOR 8GB + FLUX2
REM ---- --novram: Keep NOTHING in VRAM between steps (slower but works)
REM ---- --cpu-vae: VAE on CPU (saves 1-2GB)
REM ---- --reserve-vram 1.0: Keep 1GB free for system
REM ---- --force-fp16: Use half precision everywhere

python main.py --novram --cpu-vae --reserve-vram 1.0 --force-fp16

echo.
echo ======================================
echo        ComfyUI Has Exited
echo ======================================
pause