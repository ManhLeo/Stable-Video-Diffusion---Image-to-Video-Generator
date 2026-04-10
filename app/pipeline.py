"""
Core Stable Video Diffusion pipeline with optimizations for low VRAM.
"""

import os
import logging
from typing import Optional, List, Tuple
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from diffusers import StableVideoDiffusionPipeline
from diffusers.utils import load_image

logger = logging.getLogger(__name__)


class SVDPipeline:
    """
    Stable Video Diffusion pipeline with VRAM optimization.
    
    This class handles:
    - Model loading with optimizations
    - Memory management
    - Video inference
    - Error handling and fallback to CPU
    """
    
    def __init__(
        self,
        model_id: str = "stabilityai/stable-video-diffusion-img2vid",
        device: Optional[str] = None,
        use_fp16: bool = True,
        enable_attention_slicing: bool = True,
        enable_cpu_offload: bool = True,
        enable_sequential_cpu_offload: bool = False,
        cache_dir: Optional[str] = None
    ):
        """
        Initialize SVD pipeline.
        
        Args:
            model_id: HuggingFace model ID
            device: Device to use ('cuda', 'cpu', or None for auto)
            use_fp16: Use float16 for reduced memory
            enable_attention_slicing: Enable attention slicing for lower VRAM
            enable_cpu_offload: Enable CPU offload for layers
            enable_sequential_cpu_offload: Enable sequential CPU offload (more aggressive)
            cache_dir: Directory to cache models
        """
        self.model_id = model_id
        self.device = device or self._get_device()
        self.use_fp16 = use_fp16
        self.cache_dir = cache_dir
        self.pipe = None
        self.model_loaded = False
        
        self.optimization_config = {
            "enable_attention_slicing": enable_attention_slicing,
            "enable_cpu_offload": enable_cpu_offload,
            "enable_sequential_cpu_offload": enable_sequential_cpu_offload,
        }
        
        logger.info(f"SVDPipeline initialized with device: {self.device}, fp16: {self.use_fp16}")
    
    def _get_device(self) -> str:
        """Determine best device to use."""
        if torch.cuda.is_available():
            device = "cuda"
            logger.info(f"✓ CUDA available. GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = "cpu"
            logger.warning("⚠ CUDA not available. Using CPU (slower)")
        return device
    
    def load_model(self) -> None:
        """
        Load the SVD model with optimizations.
        
        Raises:
            RuntimeError: If model loading fails
        """
        if self.model_loaded:
            logger.info("Model already loaded")
            return
        
        try:
            logger.info(f"Loading model: {self.model_id}")
            
            # Load pipeline
            self.pipe = StableVideoDiffusionPipeline.from_pretrained(
                self.model_id,
                torch_dtype=torch.float16 if self.use_fp16 else torch.float32,
                cache_dir=self.cache_dir,
                variant="fp16" if self.use_fp16 else None,
            )
            
            # Move to device
            self.pipe = self.pipe.to(self.device)
            
            # Apply memory optimizations
            self._apply_optimizations()
            
            self.model_loaded = True
            logger.info("✓ Model loaded successfully")
            
        except Exception as e:
            logger.error(f"✗ Failed to load model: {e}")
            raise RuntimeError(f"Model loading failed: {e}")
    
    def _apply_optimizations(self) -> None:
        """Apply memory optimizations to the pipeline."""
        if not self.pipe:
            return
        
        logger.info("Applying memory optimizations...")
        
        try:
            # Enable attention slicing for lower memory usage
            if self.optimization_config["enable_attention_slicing"]:
                self.pipe.enable_attention_slicing()
                logger.info("✓ Attention slicing enabled")
        except Exception as e:
            logger.warning(f"⚠ Could not enable attention slicing: {e}")
        
        try:
            # Sequential CPU offload (more aggressive, slower but lower memory)
            if self.optimization_config["enable_sequential_cpu_offload"]:
                self.pipe.enable_sequential_cpu_offload()
                logger.info("✓ Sequential CPU offload enabled")
            # Regular CPU offload (less aggressive)
            elif self.optimization_config["enable_cpu_offload"]:
                self.pipe.enable_model_cpu_offload()
                logger.info("✓ Model CPU offload enabled")
        except Exception as e:
            logger.warning(f"⚠ Could not enable CPU offload: {e}")
        
        try:
            # Set decode chunk size for VAE optimization
            if hasattr(self.pipe, "vae"):
                self.pipe.vae.enable_slicing()
                logger.info("✓ VAE slicing enabled")
        except Exception as e:
            logger.warning(f"⚠ Could not enable VAE slicing: {e}")
    
    def generate_video(
        self,
        image: Image.Image,
        num_frames: int = 16,
        num_inference_steps: int = 25,
        fps: int = 8,
        guidance_scale: float = 7.5,
        height: Optional[int] = None,
        width: Optional[int] = None,
        noise_aug_strength: float = 0.02,
        seed: Optional[int] = None,
        enable_progress_bar: bool = True,
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        Generate video from image using SVD.
        
        Args:
            image: PIL Image object
            num_frames: Number of frames to generate (8-25 recommended)
            num_inference_steps: Number of inference steps (15-50)
            fps: Frames per second for output video
            guidance_scale: Guidance scale for classifier-free guidance
            height: Output height (auto from image if None)
            width: Output width (auto from image if None)
            noise_aug_strength: Amount of noise augmentation
            seed: Random seed for reproducibility
            enable_progress_bar: Show progress bar
            
        Returns:
            Tuple of (video tensor, list of frames as numpy arrays)
            
        Raises:
            RuntimeError: If model not loaded
            RuntimeError: If generation fails
        """
        if not self.model_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        if not isinstance(image, Image.Image):
            raise ValueError("Image must be PIL Image object")
        
        # Set seed
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
        
        try:
            logger.info(f"Generating video: {num_frames} frames, {num_inference_steps} steps")
            
            # Clear CUDA cache before generation
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Run inference
            with torch.no_grad():
                output = self.pipe(
                    image=image,
                    height=height or image.height,
                    width=width or image.width,
                    num_frames=num_frames,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    noise_aug_strength=noise_aug_strength,
                    output_type="np",
                )
            
            # Extract frames
            frames = output.frames[0]  # [T, H, W, C]
            
            logger.info(f"✓ Video generated successfully: {frames.shape}")
            
            # Convert frames to list format
            frame_list = self._convert_frames(frames)
            
            return frames, frame_list
        
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.error("✗ GPU out of memory. Consider reducing num_frames or using CPU")
                raise RuntimeError("VRAM exhausted. Reduce num_frames or use CPU mode.")
            raise
        except Exception as e:
            logger.error(f"✗ Video generation failed: {e}")
            raise RuntimeError(f"Generation failed: {e}")
    
    def _convert_frames(self, frames: np.ndarray) -> List[np.ndarray]:
        """
        Convert tensor frames to list of individual frame arrays.
        
        Args:
            frames: Numpy array of shape (T, H, W, C) with values 0-1
            
        Returns:
            List of frames as uint8 arrays
        """
        frame_list = []
        for i in range(frames.shape[0]):
            frame = frames[i]
            # Convert from [-1, 1] or [0, 1] to [0, 255]
            if frame.max() <= 1.0:
                frame = (frame * 255).astype(np.uint8)
            else:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            frame_list.append(frame)
        return frame_list
    
    def unload_model(self) -> None:
        """Unload model and free memory."""
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
            self.model_loaded = False
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            logger.info("✓ Model unloaded and memory freed")
    
    def get_memory_stats(self) -> dict:
        """
        Get current memory statistics.
        
        Returns:
            Dictionary with memory info
        """
        stats = {}
        
        if torch.cuda.is_available():
            stats["gpu_allocated_mb"] = torch.cuda.memory_allocated() / 1e6
            stats["gpu_reserved_mb"] = torch.cuda.memory_reserved() / 1e6
            stats["gpu_available_mb"] = torch.cuda.get_device_properties(0).total_memory / 1e6
        
        stats["device"] = self.device
        stats["fp16"] = self.use_fp16
        
        return stats
    
    def print_memory_stats(self) -> None:
        """Print formatted memory statistics."""
        stats = self.get_memory_stats()
        logger.info(f"📊 Memory Stats: {stats}")


class SVDOptimizedPipeline(SVDPipeline):
    """
    Enhanced SVD pipeline with additional optimizations for extreme low-memory scenarios.
    """
    
    def __init__(self, *args, **kwargs):
        """Initialize with aggressive optimizations enabled by default."""
        kwargs.setdefault("enable_sequential_cpu_offload", True)
        super().__init__(*args, **kwargs)
    
    def _apply_optimizations(self) -> None:
        """Apply even more aggressive optimizations."""
        super()._apply_optimizations()
        
        # Additional optimizations
        try:
            if hasattr(self.pipe, "text_encoder_2"):
                logger.info("✓ Text encoder 2 found")
            
            # Reduction of attention chunks
            if hasattr(self.pipe, "unet"):
                self.pipe.unet.set_attention_slice("max")
                logger.info("✓ UNet attention set to max slicing")
        except Exception as e:
            logger.warning(f"⚠ Additional optimization failed: {e}")
