"""
Example scripts demonstrating how to use SVD programmatically.
Run these to learn the API and test your setup.
"""

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
from app.pipeline import SVDPipeline, SVDOptimizedPipeline
from app.utils import load_image, save_frames_to_video, save_frames_individually

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def example_basic_usage():
    """Example 1: Basic video generation."""
    print("\n" + "=" * 60)
    print("Example 1: Basic Usage")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = SVDPipeline(device="cuda", use_fp16=True)
    pipeline.load_model()
    
    # Create a dummy image for testing (white square)
    from PIL import Image
    import numpy as np
    
    # Create test image
    test_image = Image.new("RGB", (512, 512), color=(200, 200, 200))
    
    # Generate video
    video_tensor, frames = pipeline.generate_video(
        image=test_image,
        num_frames=16,
        num_inference_steps=25,
    )
    
    # Save video
    output_path = "outputs/example_basic.mp4"
    save_frames_to_video(frames, output_path, fps=8)
    
    print(f"✓ Video saved to {output_path}")
    print(f"✓ Generated {len(frames)} frames")


def example_with_seed():
    """Example 2: Reproducible generation with seed."""
    print("\n" + "=" * 60)
    print("Example 2: Reproducible Generation (Same Seed)")
    print("=" * 60)
    
    from PIL import Image
    
    pipeline = SVDPipeline()
    pipeline.load_model()
    
    # Create test image
    test_image = Image.new("RGB", (512, 512), color=(100, 150, 200))
    
    # Generate twice with same seed
    seed = 42
    
    print("Generating video 1 with seed=42...")
    video1, frames1 = pipeline.generate_video(
        image=test_image,
        num_frames=8,
        num_inference_steps=15,
        seed=seed,
    )
    
    print("Generating video 2 with seed=42...")
    video2, frames2 = pipeline.generate_video(
        image=test_image,
        num_frames=8,
        num_inference_steps=15,
        seed=seed,
    )
    
    # Compare
    import numpy as np
    if np.allclose(frames1[0], frames2[0]):
        print("✓ Both generations are identical (as expected)")
    else:
        print("⚠ Generations differ (may happen with CPU or due to randomness)")


def example_batch_processing():
    """Example 3: Batch processing multiple images."""
    print("\n" + "=" * 60)
    print("Example 3: Batch Processing")
    print("=" * 60)
    
    from PIL import Image
    from app.main import VideoGenerator
    
    # Create test images
    test_images = []
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    
    for i, color in enumerate(colors):
        img = Image.new("RGB", (512, 512), color=color)
        path = f"temp_test_{i}.jpg"
        img.save(path)
        test_images.append(path)
    
    # Batch generate
    generator = VideoGenerator()
    results = generator.batch_generate(
        image_paths=test_images,
        output_dir="outputs",
        num_frames=8,
        num_inference_steps=15,
    )
    
    print(f"✓ Generated {len(results)} videos")
    for result in results:
        if "error" not in result:
            print(f"  - {result['video_path']}")
    
    # Cleanup
    for img_path in test_images:
        os.remove(img_path)


def example_parameter_tuning():
    """Example 4: Experimenting with parameters."""
    print("\n" + "=" * 60)
    print("Example 4: Parameter Tuning")
    print("=" * 60)
    
    from PIL import Image
    
    pipeline = SVDOptimizedPipeline()
    pipeline.load_model()
    
    test_image = Image.new("RGB", (512, 512), color=(150, 200, 150))
    
    parameters = [
        {"num_frames": 8, "num_inference_steps": 15, "guidance_scale": 5.0, "name": "fast"},
        {"num_frames": 16, "num_inference_steps": 25, "guidance_scale": 7.5, "name": "balanced"},
        {"num_frames": 20, "num_inference_steps": 50, "guidance_scale": 10.0, "name": "quality"},
    ]
    
    for params in parameters:
        name = params.pop("name")
        print(f"\nGenerating with preset: {name}")
        print(f"  Parameters: {params}")
        
        video_tensor, frames = pipeline.generate_video(
            image=test_image,
            **params
        )
        
        output_path = f"outputs/example_preset_{name}.mp4"
        save_frames_to_video(frames, output_path, fps=8)
        print(f"  ✓ Saved to {output_path}")


def example_memory_monitoring():
    """Example 5: Monitor memory usage."""
    print("\n" + "=" * 60)
    print("Example 5: Memory Monitoring")
    print("=" * 60)
    
    import torch
    from PIL import Image
    
    pipeline = SVDOptimizedPipeline()
    
    print("\nBefore model load:")
    print(pipeline.get_memory_stats())
    
    pipeline.load_model()
    
    print("\nAfter model load:")
    print(pipeline.get_memory_stats())
    
    test_image = Image.new("RGB", (512, 512), color=(100, 100, 100))
    
    print("\nGenerating video...")
    video_tensor, frames = pipeline.generate_video(
        image=test_image,
        num_frames=8,
        num_inference_steps=15,
    )
    
    print("\nAfter generation:")
    print(pipeline.get_memory_stats())
    
    pipeline.unload_model()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    print("\nAfter unloading model:")
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        print(f"GPU Memory Allocated: {allocated:.2f}GB")


def example_save_frames():
    """Example 6: Save individual frames."""
    print("\n" + "=" * 60)
    print("Example 6: Save Individual Frames")
    print("=" * 60)
    
    from PIL import Image
    
    pipeline = SVDPipeline()
    pipeline.load_model()
    
    test_image = Image.new("RGB", (512, 512), color=(50, 100, 150))
    
    video_tensor, frames = pipeline.generate_video(
        image=test_image,
        num_frames=8,
        num_inference_steps=15,
    )
    
    # Save frames
    frames_dir = "outputs/example_frames"
    frame_paths = save_frames_individually(frames, frames_dir)
    
    print(f"✓ Saved {len(frame_paths)} frames to {frames_dir}")
    
    # Also save video
    video_path = "outputs/example_with_frames.mp4"
    save_frames_to_video(frames, video_path, fps=8)
    print(f"✓ Saved video to {video_path}")


def example_cpu_fallback():
    """Example 7: CPU fallback for testing."""
    print("\n" + "=" * 60)
    print("Example 7: CPU Mode (for testing, very slow)")
    print("=" * 60)
    
    from PIL import Image
    
    print("Creating pipeline with CPU device...")
    pipeline = SVDPipeline(device="cpu", use_fp16=False)
    pipeline.load_model()
    
    test_image = Image.new("RGB", (512, 512), color=(200, 50, 50))
    
    print("Generating video (this will be VERY slow on CPU)...")
    print("⏳ This may take several minutes...\n")
    
    video_tensor, frames = pipeline.generate_video(
        image=test_image,
        num_frames=4,  # Reduce for CPU
        num_inference_steps=10,  # Reduce for CPU
        enable_progress_bar=True,
    )
    
    output_path = "outputs/example_cpu.mp4"
    save_frames_to_video(frames, output_path, fps=4)
    print(f"✓ Video saved to {output_path}")


def main():
    """Run all examples."""
    print("\n" + "=" * 70)
    print("SVD - Stable Video Diffusion Examples")
    print("=" * 70)
    print("\nSelect an example to run:")
    print("  1. Basic Usage")
    print("  2. Reproducible Generation (Same Seed)")
    print("  3. Batch Processing")
    print("  4. Parameter Tuning")
    print("  5. Memory Monitoring")
    print("  6. Save Individual Frames")
    print("  7. CPU Mode (very slow - for testing)")
    print("  8. Run All Examples")
    
    choice = input("\nEnter your choice (1-8): ").strip()
    
    # Create outputs directory
    os.makedirs("outputs", exist_ok=True)
    
    examples = {
        "1": example_basic_usage,
        "2": example_with_seed,
        "3": example_batch_processing,
        "4": example_parameter_tuning,
        "5": example_memory_monitoring,
        "6": example_save_frames,
        "7": example_cpu_fallback,
    }
    
    if choice == "8":
        # Run all
        for example_func in examples.values():
            try:
                example_func()
            except Exception as e:
                logger.error(f"Example failed: {e}")
                input("Press Enter to continue...")
    elif choice in examples:
        try:
            examples[choice]()
        except Exception as e:
            logger.error(f"Example failed: {e}")
    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()
