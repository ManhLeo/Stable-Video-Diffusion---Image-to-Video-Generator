#!/bin/bash

# ============================================================
# Stable Video Diffusion - Quick Start Script (Linux/macOS)
# ============================================================

set -e

echo ""
echo "============================================================"
echo "> SVD - Stable Video Diffusion"
echo "============================================================"
echo ""
echo "Choose an option:"
echo "  1. CLI - Single image to video"
echo "  2. Gradio - Web interface (RECOMMENDED)"
echo "  3. FastAPI - REST API with docs"
echo "  4. Verify setup"
echo "  5. Install dependencies"
echo "  6. Exit"
echo ""

read -p "Enter your choice (1-6): " choice

case $choice in
    1)
        echo ""
        read -p "Enter image path: " image
        
        if [ -z "$image" ]; then
            echo "Error: No image path provided"
            exit 1
        fi
        
        echo ""
        echo "Running video generation..."
        python app/main.py --image "$image" --output "outputs/video.mp4"
        ;;
    
    2)
        echo ""
        echo "Starting Gradio interface..."
        echo "Open http://localhost:7860 in your browser"
        echo "Press Ctrl+C to stop"
        echo ""
        python api/gradio_app.py
        ;;
    
    3)
        echo ""
        echo "Starting FastAPI server..."
        echo "Open http://localhost:8000/docs in your browser"
        echo "Press Ctrl+C to stop"
        echo ""
        python -m uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
        ;;
    
    4)
        echo ""
        echo "Verifying setup..."
        python tests/verify_setup.py
        ;;
    
    5)
        echo ""
        echo "Installing dependencies..."
        pip install -r requirements.txt
        echo ""
        echo "Installation complete!"
        ;;
    
    6)
        exit 0
        ;;
    
    *)
        echo "Invalid choice"
        exit 1
        ;;
esac
