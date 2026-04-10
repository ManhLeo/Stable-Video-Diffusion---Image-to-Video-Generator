"""
Main inference script for Stable Video Diffusion.
Supports both programmatic use and CLI interface.
"""

import os
import sys
import logging
import argparse
from pathlib import Path
from typing import Optional
from datetime import datetime

import torch
from PIL import Image

from pipeline import SVDPipeline, SVDOptimizedPipeline
from utils import (
    load_image,
    save_frames_to_video,
    save_frames_individually,
    validate_image_format,
    log_memory_usage,
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class VideoGenerator:
    """Unified interface for video generation."""
    
    def __init__(
        self,
        model_id: str = "stabilityai/stable-video-diffusion-img2vid",
        device: Optional[str] = None,
        use_fp16: bool = True,
        use_optimized: bool = False,
        cache_dir: Optional[str] = None,
    ):
        """
        Initialize video generator.
        
        Args:
            model_id: HuggingFace model ID
            device: Device to use
            use_fp16: Use float16
            use_optimized: Use aggressive optimizations
            cache_dir: Model cache directory
        """
        PipelineClass = SVDOptimizedPipeline if use_optimized else SVDPipeline
        
        self.pipeline = PipelineClass(
            model_id=model_id,
            device=device,
            use_fp16=use_fp16,
            cache_dir=cache_dir,
        )
        
        self.output_dir = "outputs"
        os.makedirs(self.output_dir, exist_ok=True)
    
    def generate_from_image(
        self,
        image_path: str,
        output_video_path: Optional[str] = None,
        num_frames: int = 16,
        num_inference_steps: int = 25,
        fps: int = 8,
        guidance_scale: float = 7.5,
        noise_aug_strength: float = 0.02,
        seed: Optional[int] = None,
        save_frames: bool = False,
        show_memory: bool = True,
    ) -> dict:
        """
        Generate video from single image.
        
        Args:
            image_path: Path to input image
            output_video_path: Path to save video (auto-generated if None)
            num_frames: Number of frames
            num_inference_steps: Inference steps
            fps: Frames per second
            guidance_scale: Guidance scale
            noise_aug_strength: Noise augmentation
            seed: Random seed
            save_frames: Save individual frames as PNG
            show_memory: Show memory statistics
            
        Returns:
            Dictionary with generation results
        """
        logger.info("=" * 60)
        logger.info("🎬 Starting Video Generation")
        logger.info("=" * 60)
        
        # Validate input
        if not validate_image_format(image_path):
            raise ValueError(f"Unsupported image format: {image_path}")
        
        # Load model
        logger.info("Step 1: Loading model...")
        self.pipeline.load_model()
        
        if show_memory:
            log_memory_usage()
        
        # Load image
        logger.info("Step 2: Loading and processing image...")
        image = load_image(image_path)
        
        # Generate video
        logger.info("Step 3: Generating video...")
        video_tensor, frames = self.pipeline.generate_video(
            image=image,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            fps=fps,
            guidance_scale=guidance_scale,
            noise_aug_strength=noise_aug_strength,
            seed=seed,
        )
        
        # Generate output path if not provided
        if output_video_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_video_path = os.path.join(self.output_dir, f"video_{timestamp}.mp4")
        
        # Save video
        logger.info("Step 4: Saving video...")
        os.makedirs(os.path.dirname(output_video_path) if os.path.dirname(output_video_path) else self.output_dir, exist_ok=True)
        save_frames_to_video(frames, output_video_path, fps=fps)
        
        # Optionally save frames
        frames_dir = None
        if save_frames:
            frames_dir = output_video_path.replace(".mp4", "_frames")
            logger.info("Step 5: Saving individual frames...")
            save_frames_individually(frames, frames_dir)
        
        if show_memory:
            log_memory_usage()
        
        logger.info("=" * 60)
        logger.info("✓ Video generation completed successfully!")
        logger.info("=" * 60)
        
        return {
            "video_path": output_video_path,
            "frames_dir": frames_dir,
            "num_frames": len(frames),
            "fps": fps,
            "image_shape": (video_tensor.shape[2], video_tensor.shape[3]),
            "device": self.pipeline.device,
        }
    
    def batch_generate(
        self,
        image_paths: list,
        output_dir: Optional[str] = None,
        **kwargs
    ) -> list:
        """
        Generate videos from multiple images.
        
        Args:
            image_paths: List of image paths
            output_dir: Directory to save videos
            **kwargs: Additional generation arguments
            
        Returns:
            List of generation results
        """
        if output_dir is None:
            output_dir = self.output_dir
        
        os.makedirs(output_dir, exist_ok=True)
        results = []
        
        for i, image_path in enumerate(image_paths):
            logger.info(f"\n[{i+1}/{len(image_paths)}] Processing: {image_path}")
            
            try:
                output_path = os.path.join(output_dir, f"video_{i:03d}.mp4")
                result = self.generate_from_image(
                    image_path=image_path,
                    output_video_path=output_path,
                    show_memory=False,
                    **kwargs
                )
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to process {image_path}: {e}")
                results.append({"error": str(e), "image_path": image_path})
        
        return results


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Stable Video Diffusion - Image to Video Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python main.py --image input.jpg --output video.mp4
  
  # With custom parameters
  python main.py --image input.jpg --frames 24 --steps 50 --fps 16
  
  # Optimized for low VRAM
  python main.py --image input.jpg --optimized --frames 8
  
  # Save individual frames
  python main.py --image input.jpg --save-frames
  
  # Batch processing
  python main.py --batch image1.jpg image2.jpg image3.jpg --output-dir outputs/
        """
    )
    
    # Input/Output arguments
    parser.add_argument("--image", type=str, help="Path to input image")
    parser.add_argument("--batch", nargs="+", help="Batch process multiple images")
    parser.add_argument("--output", "-o", type=str, help="Output video path")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory for batch processing")
    
    # Generation parameters
    parser.add_argument("--frames", type=int, default=16, help="Number of frames (8-25)")
    parser.add_argument("--steps", type=int, default=25, help="Inference steps (15-50)")
    parser.add_argument("--fps", type=int, default=8, help="Frames per second")
    parser.add_argument("--guidance", type=float, default=7.5, help="Guidance scale")
    parser.add_argument("--noise", type=float, default=0.02, help="Noise augmentation strength")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    
    # Optimization flags
    parser.add_argument("--optimized", action="store_true", help="Use aggressive optimizations for low VRAM")
    parser.add_argument("--device", choices=["cuda", "cpu"], help="Device to use (auto by default)")
    parser.add_argument("--fp32", action="store_true", help="Use float32 instead of float16")
    
    # Output options
    parser.add_argument("--save-frames", action="store_true", help="Save individual frames as PNG")
    parser.add_argument("--cache-dir", type=str, help="Model cache directory")
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.image and not args.batch:
        parser.print_help()
        sys.exit(1)
    
    # Validate frame count
    if not (8 <= args.frames <= 25):
        logger.error("❌ num_frames must be between 8 and 25")
        sys.exit(1)
    
    # Create generator
    generator = VideoGenerator(
        device=args.device,
        use_fp16=not args.fp32,
        use_optimized=args.optimized,
        cache_dir=args.cache_dir,
    )
    
    # Single image processing
    if args.image:
        try:
            result = generator.generate_from_image(
                image_path=args.image,
                output_video_path=args.output,
                num_frames=args.frames,
                num_inference_steps=args.steps,
                fps=args.fps,
                guidance_scale=args.guidance,
                noise_aug_strength=args.noise,
                seed=args.seed,
                save_frames=args.save_frames,
            )
            logger.info(f"\n✓ Video saved to: {result['video_path']}")
        except Exception as e:
            logger.error(f"❌ Error: {e}")
            sys.exit(1)
    
    # Batch processing
    elif args.batch:
        try:
            results = generator.batch_generate(
                image_paths=args.batch,
                output_dir=args.output_dir,
                num_frames=args.frames,
                num_inference_steps=args.steps,
                fps=args.fps,
                guidance_scale=args.guidance,
                noise_aug_strength=args.noise,
                seed=args.seed,
                save_frames=args.save_frames,
            )
            
            # Print summary
            logger.info("\n" + "=" * 60)
            logger.info("✓ Batch processing complete!")
            logger.info("=" * 60)
            for i, result in enumerate(results):
                if "error" in result:
                    logger.error(f"  [{i+1}] ❌ {result['image_path']}: {result['error']}")
                else:
                    logger.info(f"  [{i+1}] ✓ {result['video_path']}")
        except Exception as e:
            logger.error(f"❌ Batch processing error: {e}")
            sys.exit(1)


if __name__ == "__main__":
    main()
