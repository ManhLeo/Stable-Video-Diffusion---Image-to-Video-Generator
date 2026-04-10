@echo off
REM ============================================================
REM Stable Video Diffusion - Quick Start Script (Windows)
REM ============================================================

setlocal enabledelayedexpansion

echo.
echo ============================================================
echo ^> SVD - Stable Video Diffusion
echo ============================================================
echo.
echo Choose an option:
echo   1. CLI - Single image to video
echo   2. Gradio - Web interface (RECOMMENDED)
echo   3. FastAPI - REST API with docs
echo   4. Verify setup
echo   5. Install dependencies
echo   6. Exit
echo.

set /p choice=Enter your choice (1-6): 

if "%choice%"=="1" (
    echo.
    set /p image=Enter image path: 
    if "!image!"=="" (
        echo Error: No image path provided
        exit /b 1
    )
    
    echo.
    echo Running video generation...
    python app/main.py --image "!image!" --output "outputs\video.mp4"
    
) else if "%choice%"=="2" (
    echo.
    echo Starting Gradio interface...
    echo Open http://localhost:7860 in your browser
    echo Press Ctrl+C to stop
    echo.
    python api/gradio_app.py
    
) else if "%choice%"=="3" (
    echo.
    echo Starting FastAPI server...
    echo Open http://localhost:8000/docs in your browser
    echo Press Ctrl+C to stop
    echo.
    python -m uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
    
) else if "%choice%"=="4" (
    echo.
    echo Verifying setup...
    python tests/verify_setup.py
    
) else if "%choice%"=="5" (
    echo.
    echo Installing dependencies...
    pip install -r requirements.txt
    echo.
    echo Installation complete!
    
) else if "%choice%"=="6" (
    exit /b 0
    
) else (
    echo Invalid choice
    exit /b 1
)

endlocal
