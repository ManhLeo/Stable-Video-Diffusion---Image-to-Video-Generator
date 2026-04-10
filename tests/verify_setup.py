"""
Test script for Stable Video Diffusion setup verification.
Run this to verify your installation before using the system.
"""

import os
import sys
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)


def test_python_version():
    """Check Python version."""
    logger.info("🔍 Checking Python version...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        logger.info(f"✓ Python {version.major}.{version.minor} (OK)")
        return True
    else:
        logger.error(f"✗ Python 3.8+ required, found {version.major}.{version.minor}")
        return False


def test_packages():
    """Test if all required packages are installed."""
    logger.info("🔍 Checking Python packages...")
    
    required_packages = {
        "torch": "PyTorch",
        "torchvision": "TorchVision",
        "transformers": "Transformers",
        "diffusers": "Diffusers",
        "fastapi": "FastAPI",
        "gradio": "Gradio",
        "pydantic": "Pydantic",
        "PIL": "Pillow",
        "cv2": "OpenCV",
        "numpy": "NumPy",
        "imageio": "ImageIO",
    }
    
    all_ok = True
    for package, name in required_packages.items():
        try:
            __import__(package)
            logger.info(f"✓ {name}")
        except ImportError:
            logger.error(f"✗ {name} not installed")
            all_ok = False
    
    return all_ok


def test_cuda():
    """Test CUDA availability."""
    logger.info("🔍 Checking CUDA support...")
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            logger.info(f"✓ CUDA available - GPU: {gpu_name} ({vram:.1f}GB VRAM)")
            return True
        else:
            logger.warning("⚠ CUDA not available - will use CPU (slower)")
            return True  # Not a failure, just slower
    except Exception as e:
        logger.error(f"✗ CUDA check failed: {e}")
        return False


def test_ffmpeg():
    """Test FFmpeg availability."""
    logger.info("🔍 Checking FFmpeg...")
    try:
        import subprocess
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True, timeout=5)
        if result.returncode == 0:
            logger.info("✓ FFmpeg installed")
            return True
        else:
            logger.warning("⚠ FFmpeg not found - video saving may fail")
            return False
    except FileNotFoundError:
        logger.warning("⚠ FFmpeg not found in PATH")
        return False
    except Exception as e:
        logger.warning(f"⚠ FFmpeg check failed: {e}")
        return False


def test_directories():
    """Test if project directories exist."""
    logger.info("🔍 Checking project structure...")
    
    required_dirs = [
        "app",
        "api",
        "configs",
        "outputs",
    ]
    
    all_ok = True
    for dir_name in required_dirs:
        dir_path = Path(dir_name)
        if dir_path.exists() and dir_path.is_dir():
            logger.info(f"✓ {dir_name}/")
        else:
            logger.error(f"✗ {dir_name}/ not found")
            all_ok = False
    
    return all_ok


def test_files():
    """Test if required files exist."""
    logger.info("🔍 Checking required files...")
    
    required_files = [
        "app/main.py",
        "app/pipeline.py",
        "app/utils.py",
        "api/app.py",
        "api/gradio_app.py",
        "configs/config.yaml",
        "requirements.txt",
        "README.md",
    ]
    
    all_ok = True
    for file_name in required_files:
        file_path = Path(file_name)
        if file_path.exists() and file_path.is_file():
            size = file_path.stat().st_size
            logger.info(f"✓ {file_name} ({size} bytes)")
        else:
            logger.error(f"✗ {file_name} not found")
            all_ok = False
    
    return all_ok


def test_imports():
    """Test if main modules can be imported."""
    logger.info("🔍 Testing module imports...")
    
    try:
        sys.path.insert(0, str(Path.cwd()))
        
        from app.utils import load_image, save_frames_to_video
        logger.info("✓ app.utils")
        
        from app.pipeline import SVDPipeline, SVDOptimizedPipeline
        logger.info("✓ app.pipeline")
        
        from app.main import VideoGenerator
        logger.info("✓ app.main")
        
        return True
    except ImportError as e:
        logger.error(f"✗ Import failed: {e}")
        return False


def main():
    """Run all tests."""
    logger.info("=" * 60)
    logger.info("🧪 SVD System Setup Verification")
    logger.info("=" * 60)
    
    tests = [
        ("Python Version", test_python_version),
        ("Package Dependencies", test_packages),
        ("CUDA Support", test_cuda),
        ("FFmpeg", test_ffmpeg),
        ("Project Structure", test_directories),
        ("Required Files", test_files),
        ("Module Imports", test_imports),
    ]
    
    results = []
    for test_name, test_func in tests:
        logger.info("")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            logger.error(f"✗ {test_name} test error: {e}")
            results.append((test_name, False))
    
    # Summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("📊 Test Summary")
    logger.info("=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        logger.info(f"{status}: {test_name}")
    
    logger.info("")
    logger.info(f"Result: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("✓ All systems ready! You can now use SVD.")
        return 0
    else:
        logger.error("✗ Some checks failed. Please fix the issues above.")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
