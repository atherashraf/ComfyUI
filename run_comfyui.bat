@echo off
title ComfyUI - RTX 4070 Laptop 8GB - Flux 1 / Flux 2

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
echo       Starting ComfyUI
echo       Flux 1 + Flux 2 Compatible
echo ======================================
echo.

REM ---- 8GB VRAM configuration
REM ---- novram = maximum VRAM saving
REM ---- cpu-vae = keep VAE on CPU
REM ---- reserve-vram 1.0 = reserve approximately 1GB
REM ---- force-fp16 = use FP16 where supported

python main.py --novram --cpu-vae --reserve-vram 1.0 --force-fp16

echo.

echo ======================================
echo          ComfyUI Has Exited
echo ======================================
echo.

pause