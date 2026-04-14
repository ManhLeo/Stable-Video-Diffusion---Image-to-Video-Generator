# -*- coding: utf-8 -*-
"""
Stable Video Diffusion Command-Line Interface.

Generate short videos from single images using SVD.

Examples:
    # Generate video from local image
    python main.py --image input.jpg
    
    # With custom parameters
    python main.py --image input.jpg --frames 25 --steps 30 --seed 42
    
    # From URL
    python main.py --image "https://example.com/image.jpg" --output video.mp4
"""

import argparse
import logging
from pathlib import Path
from typing import Optional
import sys

import torch

from inference import VideoGenerator


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def setup_parser() -> argparse.ArgumentParser:
    """Create command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Hardware-Adaptive Stable Video Diffusion CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    
    # Required arguments
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Input image path or URL",
    )
    
    # Output options
    parser.add_argument(
        "--output",
        type=str,
        default="output.mp4",
        help="Output video path (default: output.mp4)",
    )
    
    # Adaptive Profiles
    parser.add_argument(
        "--profile",
        type=str,
        choices=["auto", "low", "high"],
        default="auto",
        help="Optimization profile: auto (detect), low (max compatibility), high (max quality)",
    )
    
    # Generation parameters (clamped by profile)
    parser.add_argument(
        "--frames",
        type=int,
        default=25,
        help="Desired number of frames (will be clamped by profile limits)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=30,
        help="Inference steps (will be clamped by profile limits)",
    )
    parser.add_argument(
        "--noise-aug",
        type=float,
        default=0.02,
        help="Noise augmentation strength (default: 0.02)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    
    # Device options
    parser.add_argument(
        "--device",
        type=str,
        choices=["cuda", "cpu"],
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use",
    )
    
    # Utility options
    parser.add_argument(
        "--show-memory",
        action="store_true",
        help="Show memory statistics after generation",
    )
    
    return parser


def main() -> int:
    """Main CLI entry point."""
    parser = setup_parser()
    args = parser.parse_args()
    
    try:
        # Initialize generator with profile
        logger.info("=" * 60)
        logger.info("🚀 Hardware-Adaptive Stable Video Diffusion")
        logger.info("=" * 60)
        
        generator = VideoGenerator(
            device=args.device,
            profile=args.profile,
        )
        
        # Generate video
        logger.info("\n🎬 Starting Generation...")
        output_path, metadata = generator.generate_and_save(
            image=args.image,
            output_path=args.output,
            num_frames=args.frames,
            num_inference_steps=args.steps,
            noise_aug_strength=args.noise_aug,
            seed=args.seed,
        )
        
        # Show results
        logger.info("\n" + "=" * 60)
        logger.info("✅ Generation Complete!")
        logger.info("=" * 60)
        logger.info(f"  Output: {output_path}")
        logger.info(f"  Profile Used: {metadata['profile']}")
        logger.info(f"  Frames: {metadata['num_frames']}")
        logger.info(f"  Resolution: {metadata['resolution'][0]}x{metadata['resolution'][1]}")
        
        # Show memory stats
        if args.show_memory or True: # Always show for production visibility
            stats = metadata.get("memory_stats", {})
            logger.info("\n📊 Memory Usage:")
            logger.info(f"  GPU Allocated: {stats.get('gpu_allocated_mb', 0):.1f}MB")
            logger.info(f"  GPU Reserved:  {stats.get('gpu_reserved_mb', 0):.1f}MB")
        
        logger.info("=" * 60 + "\n")
        
        return 0
        
    except KeyboardInterrupt:
        logger.info("\n⚠️ Generation interrupted by user")
        return 130
    except torch.cuda.OutOfMemoryError:
        logger.error("\n❌ Fatal Error: CUDA Out of Memory. Even fallback failed.")
        return 1
    except Exception as e:
        logger.error(f"\n❌ Unexpected Error: {e}")
        logger.debug("", exc_info=True)
        return 1
    finally:
        if 'generator' in locals():
            generator.clear_memory()



if __name__ == "__main__":
    sys.exit(main())
