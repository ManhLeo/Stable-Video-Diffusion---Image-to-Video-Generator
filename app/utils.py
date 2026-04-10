"""
Image and video processing utilities for the SVD pipeline.
"""

import os
import logging
from typing import Optional, List, Tuple
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import imageio

logger = logging.getLogger(__name__)


def load_image(image_path: str, target_size: Tuple[int, int] = (512, 512)) -> Image.Image:
    """
    Load and preprocess an image for video generation.
    
    Args:
        image_path: Path to the input image (JPG/PNG)
        target_size: Target size for resizing (default: 512x512)
        
    Returns:
        PIL Image object
        
    Raises:
        FileNotFoundError: If image file doesn't exist
        ValueError: If image format is not supported
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    # Load image
    img = Image.open(image_path)
    
    # Convert RGBA to RGB if needed
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    
    # Resize maintaining aspect ratio and padding
    img = resize_image_with_padding(img, target_size)
    
    logger.info(f"✓ Image loaded and resized to {target_size}")
    return img


def resize_image_with_padding(
    image: Image.Image, 
    target_size: Tuple[int, int]
) -> Image.Image:
    """
    Resize image with padding to maintain aspect ratio.
    
    Args:
        image: PIL Image
        target_size: Target (width, height)
        
    Returns:
        Resized PIL Image
    """
    original_width, original_height = image.size
    target_width, target_height = target_size
    
    # Calculate aspect ratios
    original_aspect = original_width / original_height
    target_aspect = target_width / target_height
    
    if original_aspect > target_aspect:
        # Image is wider than target
        new_width = target_width
        new_height = int(target_width / original_aspect)
    else:
        # Image is taller than target
        new_height = target_height
        new_width = int(target_height * original_aspect)
    
    # Resize
    image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    # Create canvas and paste
    canvas = Image.new("RGB", target_size, color=(0, 0, 0))
    offset_x = (target_width - new_width) // 2
    offset_y = (target_height - new_height) // 2
    canvas.paste(image, (offset_x, offset_y))
    
    return canvas


def save_frames_to_video(
    frames: List[np.ndarray],
    output_path: str,
    fps: int = 8,
    codec: str = "MJPG"
) -> None:
    """
    Save list of frames to MP4 video file.
    
    Args:
        frames: List of numpy arrays (H, W, C) with values 0-255
        output_path: Path to save MP4 file
        fps: Frames per second
        codec: Video codec to use
    """
    if not frames:
        raise ValueError("No frames provided")
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    
    # Use imageio for reliable MP4 writing
    try:
        # Convert frames to uint8 if needed
        frames_uint8 = []
        for frame in frames:
            if isinstance(frame, np.ndarray):
                if frame.dtype == np.float32 or frame.dtype == np.float64:
                    frame = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
                elif frame.dtype != np.uint8:
                    frame = frame.astype(np.uint8)
            frames_uint8.append(frame)
        
        # Write with imageio (uses ffmpeg)
        imageio.mimwrite(output_path, frames_uint8, fps=fps, codec="libx264", quality=8)
        logger.info(f"✓ Video saved to {output_path}")
    except Exception as e:
        logger.error(f"Error saving video: {e}")
        # Fallback: try with opencv
        try:
            _save_with_opencv(output_path, frames_uint8, fps)
        except Exception as e2:
            logger.error(f"OpenCV fallback also failed: {e2}")
            raise


def _save_with_opencv(
    output_path: str, 
    frames: List[np.ndarray], 
    fps: int
) -> None:
    """Fallback video saving using OpenCV."""
    if not frames:
        raise ValueError("No frames to save")
    
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {output_path}")
    
    for frame in frames:
        # Convert RGB to BGR for OpenCV
        if frame.ndim == 3 and frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame)
    
    out.release()
    logger.info(f"✓ Video saved to {output_path} (OpenCV)")


def save_frames_individually(
    frames: List[np.ndarray], 
    output_dir: str
) -> List[str]:
    """
    Save individual frames as PNG images.
    
    Args:
        frames: List of numpy arrays
        output_dir: Directory to save frames
        
    Returns:
        List of saved frame paths
    """
    os.makedirs(output_dir, exist_ok=True)
    saved_paths = []
    
    for i, frame in enumerate(frames):
        # Convert to PIL Image
        if isinstance(frame, np.ndarray):
            if frame.dtype == np.float32 or frame.dtype == np.float64:
                frame = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
            elif frame.dtype != np.uint8:
                frame = frame.astype(np.uint8)
        
        if frame.ndim == 2:
            # Grayscale
            img = Image.fromarray(frame, mode="L")
        else:
            # RGB
            img = Image.fromarray(frame, mode="RGB")
        
        frame_path = os.path.join(output_dir, f"frame_{i:04d}.png")
        img.save(frame_path)
        saved_paths.append(frame_path)
    
    logger.info(f"✓ Saved {len(saved_paths)} frames to {output_dir}")
    return saved_paths


def convert_tensor_to_frames(
    video_tensor: np.ndarray
) -> List[np.ndarray]:
    """
    Convert video tensor to list of frames.
    
    Args:
        video_tensor: Tensor of shape (B, C, T, H, W) or (C, T, H, W)
        
    Returns:
        List of numpy arrays in (H, W, C) format
    """
    # Remove batch dimension if present
    if video_tensor.ndim == 5:
        video_tensor = video_tensor[0]
    
    # Transpose from (C, T, H, W) to (T, H, W, C)
    if video_tensor.ndim == 4:
        video_tensor = video_tensor.transpose(1, 2, 3, 0)  # (T, H, W, C)
    
    frames = []
    for t in range(video_tensor.shape[0]):
        frame = video_tensor[t]
        
        # Clip and convert to uint8
        if frame.dtype in (np.float32, np.float64):
            frame = (np.clip(frame, -1, 1) * 127.5 + 127.5).astype(np.uint8)
        elif frame.max() <= 1.0:
            frame = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
        
        frames.append(frame)
    
    return frames


def log_memory_usage() -> None:
    """Log current GPU and system memory usage."""
    try:
        import torch
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
            logger.info(f"💾 GPU Memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")
    except Exception as e:
        logger.debug(f"Could not log GPU memory: {e}")


def validate_image_format(image_path: str) -> bool:
    """
    Validate if image file is in supported format.
    
    Args:
        image_path: Path to image file
        
    Returns:
        True if valid, False otherwise
    """
    supported_formats = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ext = Path(image_path).suffix.lower()
    return ext in supported_formats
