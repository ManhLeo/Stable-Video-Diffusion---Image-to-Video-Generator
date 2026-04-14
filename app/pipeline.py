"""
Core Stable Video Diffusion (SVD) pipeline for high-quality Image-to-Video generation.
Optimized for production use with memory management.
"""

import logging
from typing import Optional, List, Tuple, Dict, Any
import gc

import torch
import numpy as np
from PIL import Image
from diffusers import StableVideoDiffusionPipeline

logger = logging.getLogger(__name__)

# Basic CUDA optimization
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

from vram_utils import HardwareProfile

class SVDPipeline:
    """
    Refactored SVDPipeline with hardware-adaptive optimizations.
    """
    
    def __init__(
        self,
        model_id: str = "stabilityai/stable-video-diffusion-img2vid",
        device: Optional[str] = None,
        config: Optional[HardwareProfile] = None,
        cache_dir: Optional[str] = None,
    ):
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.config = config
        self.cache_dir = cache_dir
        self.pipe = None
        self.model_loaded = False
        
        logger.info(f"SVDPipeline initialized on {self.device} with profile: {config.name if config else 'Default'}")

    def load_model(self) -> None:
        """Load the SVD model with adaptive optimizations."""
        if self.model_loaded:
            return
        
        try:
            logger.info(f"Loading SVD model: {self.model_id}")
            
            torch_dtype = self.config.torch_dtype if self.config else torch.float16
            
            self.pipe = StableVideoDiffusionPipeline.from_pretrained(
                self.model_id,
                torch_dtype=torch_dtype,
                variant="fp16" if torch_dtype == torch.float16 else None,
                cache_dir=self.cache_dir
            )
            
            self._apply_optimizations()
            self.model_loaded = True
            logger.info("✓ SVDPipeline loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load SVD model: {e}")
            raise RuntimeError(f"Model loading failed: {e}")

    def _apply_optimizations(self) -> None:
        """Apply memory optimizations based on the hardware profile."""
        if not self.pipe or not self.config:
            if self.pipe:
                self.pipe.to(self.device)
            return
            
        logger.info(f"Applying optimizations for profile: {self.config.name}")
        
        # 1. Xformers (Memory Efficient Attention)
        if self.config.enable_xformers:
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
                logger.info("✓ Xformers attention enabled")
            except Exception as e:
                logger.warning(f"⚠ Could not enable Xformers: {e}")

        # 2. Attention Slicing
        if self.config.enable_attention_slicing:
            self.pipe.enable_attention_slicing()
            logger.info("✓ Attention slicing enabled")
        
        # 3. CPU Offloading
        if self.config.enable_sequential_cpu_offload:
            self.pipe.enable_sequential_cpu_offload()
            logger.info("✓ Sequential CPU offload enabled (Maximum memory saving)")
        elif self.config.enable_model_cpu_offload:
            self.pipe.enable_model_cpu_offload()
            logger.info("✓ Model CPU offload enabled")
        else:
            self.pipe.to(self.device)
            logger.info(f"✓ Pipeline moved to {self.device} (Full GPU)")

    def generate_video(
        self,
        image: Image.Image,
        num_frames: int = 14,
        num_inference_steps: int = 25,
        noise_aug_strength: float = 0.02,
        seed: Optional[int] = None,
        decode_chunk_size: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate video frames from an image.
        """
        if not self.model_loaded:
            self.load_model()
            
        if seed is not None:
            torch.manual_seed(seed)
            
        # Use profile default if not provided
        if decode_chunk_size is None and self.config:
            decode_chunk_size = self.config.decode_chunk_size
            
        try:
            logger.info(f"Generating {num_frames} frames (steps={num_inference_steps}, chunk={decode_chunk_size})...")
            
            with torch.inference_mode():
                output = self.pipe(
                    image=image,
                    num_frames=num_frames,
                    num_inference_steps=num_inference_steps,
                    noise_aug_strength=noise_aug_strength,
                    decode_chunk_size=decode_chunk_size,
                    output_type="np"
                )
            
            frames = (output.frames[0] * 255).astype(np.uint8)
            return frames
            
        except torch.cuda.OutOfMemoryError:
            logger.error("GPU Out of Memory during generation.")
            raise
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise

    def get_memory_stats(self) -> Dict[str, Any]:
        """Get GPU memory usage if available."""
        stats = {"device": self.device}
        if torch.cuda.is_available():
            stats["gpu_allocated_mb"] = torch.cuda.memory_allocated() / 1e6
            stats["gpu_reserved_mb"] = torch.cuda.memory_reserved() / 1e6
        return stats

    def _clear_memory(self) -> None:
        """Helper to clear caches."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()

