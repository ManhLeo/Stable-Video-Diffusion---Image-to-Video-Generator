"""
Gradio web interface for Stable Video Diffusion.
Provides an easy-to-use UI for video generation.
"""

import os
import logging
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import gradio as gr
import torch

from app.pipeline import SVDOptimizedPipeline
from app.utils import load_image, save_frames_to_video, convert_tensor_to_frames

logger = logging.getLogger(__name__)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

# Global pipeline
pipeline = None
outputs_dir = "outputs"
os.makedirs(outputs_dir, exist_ok=True)


def initialize_pipeline():
    """Initialize the SVD pipeline."""
    global pipeline
    logger.info("Initializing SVD pipeline...")
    
    try:
        pipeline = SVDOptimizedPipeline(
            enable_cpu_offload=True,
            enable_sequential_cpu_offload=False,
        )
        pipeline.load_model()
        logger.info("✓ Pipeline initialized successfully")
        return "✓ Model loaded successfully"
    except Exception as e:
        logger.error(f"✗ Failed to initialize pipeline: {e}")
        raise gr.Error(f"Failed to initialize: {e}")


def generate_video_interface(
    image,
    num_frames: int = 16,
    num_inference_steps: int = 25,
    fps: int = 8,
    guidance_scale: float = 7.5,
    noise_aug_strength: float = 0.02,
    seed: Optional[int] = None,
) -> Tuple[str, list]:
    """
    Generate video from image via Gradio interface.
    
    Args:
        image: PIL Image from Gradio
        num_frames: Number of frames
        num_inference_steps: Inference steps
        fps: Frames per second
        guidance_scale: Guidance scale
        noise_aug_strength: Noise augmentation
        seed: Random seed
        
    Returns:
        Tuple of (video_path, list of frames for preview)
    """
    if pipeline is None or not pipeline.model_loaded:
        raise gr.Error("Pipeline not initialized. Please load the model first.")
    
    if image is None:
        raise gr.Error("Please upload an image first.")
    
    try:
        logger.info("Starting video generation from interface...")
        
        # Validate parameters
        if not (8 <= num_frames <= 25):
            raise gr.Error("num_frames must be between 8 and 25")
        if not (15 <= num_inference_steps <= 50):
            raise gr.Error("num_inference_steps must be between 15 and 50")
        
        # Generate video
        logger.info(f"Generating with: frames={num_frames}, steps={num_inference_steps}, fps={fps}")
        
        video_tensor, frames = pipeline.generate_video(
            image=image,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            fps=fps,
            guidance_scale=guidance_scale,
            noise_aug_strength=noise_aug_strength,
            seed=seed,
        )
        
        # Save video
        import time
        timestamp = str(int(time.time()))
        video_path = os.path.join(outputs_dir, f"gradio_{timestamp}.mp4")
        save_frames_to_video(frames, video_path, fps=fps)
        
        logger.info(f"✓ Video saved to {video_path}")
        
        # Return video and frames for preview
        return video_path, frames
    
    except Exception as e:
        logger.error(f"Generation error: {e}")
        raise gr.Error(f"Generation failed: {e}")


def create_interface():
    """Create and return the Gradio interface."""
    
    with gr.Blocks(
        title="Stable Video Diffusion",
        theme=gr.themes.Soft(),
    ) as interface:
        
        gr.Markdown(
            """
            # 🎬 Stable Video Diffusion
            ### Image-to-Video Generation with SVD
            
            Convert a single image into a dynamic video using advanced diffusion models.
            All processing happens locally on your machine.
            """
        )
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown(
                    """
                    ### 📸 Input
                    Upload an image to transform into video.
                    Best results with clear, well-lit images.
                    """
                )
                
                image_input = gr.Image(
                    label="Input Image",
                    type="pil",
                    sources=["upload", "clipboard"],
                )
            
            with gr.Column(scale=1):
                gr.Markdown(
                    """
                    ### ⚙️ Generation Parameters
                    Adjust these to control video generation.
                    """
                )
                
                num_frames = gr.Slider(
                    minimum=8,
                    maximum=25,
                    value=16,
                    step=1,
                    label="Number of Frames",
                    info="More frames = longer video but more computation"
                )
                
                num_steps = gr.Slider(
                    minimum=15,
                    maximum=50,
                    value=25,
                    step=1,
                    label="Inference Steps",
                    info="More steps = better quality but slower"
                )
                
                fps = gr.Slider(
                    minimum=1,
                    maximum=30,
                    value=8,
                    step=1,
                    label="Frames Per Second (FPS)",
                    info="Higher FPS = smoother but shorter duration"
                )
                
                guidance_scale = gr.Slider(
                    minimum=0.0,
                    maximum=20.0,
                    value=7.5,
                    step=0.5,
                    label="Guidance Scale",
                    info="Higher = more faithful to input image"
                )
                
                noise_aug = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.02,
                    step=0.01,
                    label="Noise Augmentation",
                    info="Determines how noisy the initial latents are"
                )
                
                seed_input = gr.Number(
                    label="Seed",
                    value=-1,
                    precision=0,
                    info="Use -1 for random. Same seed = same result"
                )
        
        with gr.Row():
            generate_btn = gr.Button(
                "🚀 Generate Video",
                scale=2,
                variant="primary",
                size="lg"
            )
            
            status_text = gr.Textbox(
                label="Status",
                value="Ready",
                interactive=False,
                scale=1
            )
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 🎥 Output Video")
                video_output = gr.Video(label="Generated Video")
            
            with gr.Column(scale=1):
                gr.Markdown("### 📹 Frame Preview")
                frames_gallery = gr.Gallery(
                    label="Frame Preview",
                    show_label=True,
                    columns=4,
                    rows=2,
                    object_fit="scale-down",
                )
        
        with gr.Row():
            gr.Markdown(
                """
                ### 💡 Tips for Best Results
                
                1. **Image Quality**: Use high-quality, clear images
                2. **Frame Count**: 16-20 frames works well for most cases
                3. **Steps**: 25-30 balances quality and speed
                4. **Guidance**: 7.5 is good default; increase for more control
                5. **Memory**: If you run out of VRAM, reduce num_frames or steps
                
                ### 💾 Outputs
                All generated videos are saved to the `/outputs` directory.
                """
            )
        
        # Update status during generation
        def update_status(msg):
            status_text.value = msg
        
        # Connect generate button
        generate_btn.click(
            fn=lambda: status_text.update("⏳ Generating...", interactive=False),
            outputs=status_text,
            queue=False,
        ).then(
            fn=generate_video_interface,
            inputs=[
                image_input,
                num_frames,
                num_steps,
                fps,
                guidance_scale,
                noise_aug,
                seed_input,
            ],
            outputs=[video_output, frames_gallery],
            queue=True,
        ).then(
            fn=lambda: status_text.update("✓ Complete!", interactive=False),
            outputs=status_text,
        )
        
        # Examples
        gr.Examples(
            examples=[
                ["examples/sample1.jpg", 16, 25, 8, 7.5, 0.02, -1],
                ["examples/sample2.jpg", 16, 25, 8, 7.5, 0.02, -1],
            ],
            inputs=[
                image_input,
                num_frames,
                num_steps,
                fps,
                guidance_scale,
                noise_aug,
                seed_input,
            ],
            outputs=[video_output, frames_gallery],
            fn=generate_video_interface,
            cache_examples=False,
            label="Example Images (if available)",
        )
    
    return interface


def run_interface(
    share: bool = False,
    server_name: str = "0.0.0.0",
    server_port: int = 7860,
):
    """
    Run the Gradio interface.
    
    Args:
        share: Create shareable link
        server_name: Server hostname
        server_port: Server port
    """
    logger.info("🚀 Launching Gradio interface...")
    
    # Initialize pipeline
    initialize_pipeline()
    
    # Create interface
    interface = create_interface()
    
    # Launch
    interface.launch(
        share=share,
        server_name=server_name,
        server_port=server_port,
        show_error=True,
        show_api=False,
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="Create shareable link")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Server host")
    
    args = parser.parse_args()
    
    run_interface(
        share=args.share,
        server_name=args.host,
        server_port=args.port,
    )
