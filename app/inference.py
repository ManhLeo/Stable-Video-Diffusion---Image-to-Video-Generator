"""
Inference module for Stable Video Diffusion video generation.

Handles:
- Single image to video generation
- Batch processing
- Memory management during inference
- Result post-processing
"""

import logging
from pathlib import Path
from typing import Optional, Tuple, List, Union
import io

import torch
import numpy as np
from PIL import Image

from pipeline import SVDPipeline
from vram_utils import get_vram_gb, get_runtime_config, HardwareProfile, LOW_VRAM_PROFILE

logger = logging.getLogger(__name__)

class VideoGenerator:
    """
    High-level video generation interface with hardware-adaptive logic.
    """
    
    def __init__(
        self,
        model_id: str = "stabilityai/stable-video-diffusion-img2vid",
        device: str = "cuda",
        profile: str = "auto",
        cache_dir: Optional[str] = None,
    ):
        self.model_id = model_id
        self.device = device
        
        # Hardware Detection
        self.vram_gb = get_vram_gb()
        self.config = get_runtime_config(self.vram_gb, profile)
        
        logger.info("=" * 60)
        logger.info(f"Initializing VideoGenerator")
        logger.info(f"  Profile: {self.config.name}")
        logger.info(f"  VRAM: {self.vram_gb:.2f} GB")
        logger.info("=" * 60)
        
        self.pipeline: Optional[SVDPipeline] = None
        self._load_pipeline()
    
    def _load_pipeline(self) -> None:
        """Load the SVD pipeline with the current config."""
        try:
            logger.info(f"Loading SVD pipeline with {self.config.name} optimizations...")
            self.pipeline = SVDPipeline(
                model_id=self.model_id,
                device=self.device,
                config=self.config,
            )
            self.pipeline.load_model()
            
        except Exception as e:
            logger.error(f"Failed to load pipeline: {e}")
            raise
    
    def _clamp_params(self, num_frames: int, num_inference_steps: int) -> Tuple[int, int]:
        """Clamp parameters to profile limits."""
        clamped_frames = min(num_frames, self.config.max_frames)
        clamped_steps = min(num_inference_steps, self.config.max_steps)
        
        if clamped_frames != num_frames or clamped_steps != num_inference_steps:
             logger.warning(f"[CLAMP] Parameters adjusted for {self.config.name}: "
                            f"Frames {num_frames} -> {clamped_frames}, "
                            f"Steps {num_inference_steps} -> {clamped_steps}")
             
        return clamped_frames, clamped_steps

    def generate(
        self,
        image: Union[str, Path, Image.Image],
        num_frames: int = 14,
        num_inference_steps: int = 25,
        noise_aug_strength: float = 0.02,
        seed: Optional[int] = None,
        is_retry: bool = False,
    ) -> Tuple[np.ndarray, dict]:
        """
        Generate video with automatic clamping and OOM fallback.
        """
        if self.pipeline is None:
            raise RuntimeError("Pipeline not loaded")
        
        # 1. Clamp parameters
        safe_frames, safe_steps = self._clamp_params(num_frames, num_inference_steps)
        
        logger.info("=" * 60)
        logger.info(f"Generating video ({'NORMAL' if not is_retry else 'SAFE MODE - RETRY'})...")
        logger.info(f"  Profile: {self.config.name}")
        logger.info(f"  Frames: {safe_frames}")
        logger.info(f"  Steps: {safe_steps}")
        logger.info("=" * 60)
        
        try:
            # Load and process image
            if isinstance(image, (str, Path)):
                input_image = Image.open(image)
            else:
                input_image = image
            
            if input_image.mode != "RGB":
                input_image = input_image.convert("RGB")
            
            # 2. Resize if necessary based on profile limits
            if max(input_image.size) > self.config.max_resolution:
                scale = self.config.max_resolution / max(input_image.size)
                new_size = (int(input_image.width * scale), int(input_image.height * scale))
                input_image = input_image.resize(new_size, Image.LANCZOS)
                logger.info(f"[RESIZE] Image resized to {new_size} for {self.config.name}")

            # 3. Generate
            frames = self.pipeline.generate_video(
                image=input_image,
                num_frames=safe_frames,
                num_inference_steps=safe_steps,
                noise_aug_strength=noise_aug_strength,
                seed=seed,
            )
            
            memory_stats = self.pipeline.get_memory_stats()
            
            metadata = {
                "num_frames": len(frames),
                "resolution": (frames.shape[2], frames.shape[1]),
                "num_steps": safe_steps,
                "profile": self.config.name,
                "memory_stats": memory_stats,
            }
            
            return frames, metadata
            
        except torch.cuda.OutOfMemoryError:
            if not is_retry and self.config.name != "LOW_VRAM":
                logger.error("❌ CUDA Out of Memory! Triggering Safe Mode fallback...")
                
                # 1. Clear memory as much as possible
                if self.pipeline:
                    self.pipeline._clear_memory()
                    self.pipeline = None
                torch.cuda.empty_cache()
                import gc
                gc.collect()
                
                # 2. Switch to LOW_VRAM profile and reload
                self.config = LOW_VRAM_PROFILE
                self._load_pipeline()

                
                # Retry
                return self.generate(
                    image=image,
                    num_frames=num_frames,
                    num_inference_steps=num_inference_steps,
                    noise_aug_strength=noise_aug_strength,
                    seed=seed,
                    is_retry=True
                )
            else:
                logger.error("❌ CUDA Out of Memory even in Safe Mode or retry. Aborting.")
                raise
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise

    def generate_and_save(
        self,
        image: Union[str, Path, Image.Image],
        output_path: Union[str, Path],
        **kwargs,
    ) -> Tuple[Path, dict]:
        """Generate and save to disk."""
        frames, metadata = self.generate(image, **kwargs)
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        _save_video(frames, str(output_path), fps=8)
        logger.info(f"✓ Video saved: {output_path}")
        
        return output_path, metadata

    def clear_memory(self) -> None:
        if self.pipeline is not None:
            self.pipeline._clear_memory()

    def unload_pipeline(self) -> None:
        if self.pipeline is not None:
            self.pipeline._clear_memory()
            self.pipeline = None



def _save_video(
    frames: np.ndarray,
    output_path: str,
    fps: int = 8,
) -> None:
    """
    Save numpy frames to MP4 video.
    
    Args:
        frames: Numpy array (T, H, W, C)
        output_path: Path to save video
        fps: Frames per second
    """
    try:
        import imageio
    except ImportError:
        logger.error("imageio not installed. Install with: pip install imageio")
        raise
    
    # Write video
    with imageio.get_writer(output_path, fps=fps) as writer:
        for i in range(frames.shape[0]):
            writer.append_data(frames[i])


def create_generator(
    model_id: str = "stabilityai/stable-video-diffusion-img2vid",
    device: Optional[str] = None,
    **kwargs,
) -> VideoGenerator:
    """
    Convenience function to create a VideoGenerator.
    
    Args:
        model_id: HuggingFace model ID
        device: Device (auto-detect if None)
        **kwargs: Additional arguments
        
    Returns:
        VideoGenerator instance
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Auto-detected device: {device}")
    
    return VideoGenerator(model_id=model_id, device=device, **kwargs)
