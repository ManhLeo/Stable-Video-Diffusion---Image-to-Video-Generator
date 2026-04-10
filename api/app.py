"""
FastAPI application for Stable Video Diffusion.
Provides REST API endpoints for video generation.
"""

import os
import logging
import asyncio
from pathlib import Path
from typing import Optional
from datetime import datetime

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

from app.pipeline import SVDPipeline, SVDOptimizedPipeline
from app.utils import load_image, save_frames_to_video

logger = logging.getLogger(__name__)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)


# ============================================================================
# Pydantic Models
# ============================================================================

class GenerationParams(BaseModel):
    """Parameters for video generation."""
    num_frames: int = Field(
        default=16,
        ge=8,
        le=25,
        description="Number of frames (8-25)"
    )
    num_inference_steps: int = Field(
        default=25,
        ge=15,
        le=50,
        description="Inference steps (15-50)"
    )
    fps: int = Field(
        default=8,
        ge=1,
        le=60,
        description="Frames per second"
    )
    guidance_scale: float = Field(
        default=7.5,
        ge=0.0,
        le=20.0,
        description="Guidance scale"
    )
    noise_aug_strength: float = Field(
        default=0.02,
        ge=0.0,
        le=1.0,
        description="Noise augmentation strength"
    )
    seed: Optional[int] = Field(
        default=None,
        description="Random seed (None for random)"
    )
    save_frames: bool = Field(
        default=False,
        description="Save individual frames"
    )


class GenerationResponse(BaseModel):
    """Response from generation endpoint."""
    status: str
    video_url: str
    num_frames: int
    fps: int
    generation_time: float
    device: str
    message: str


class StatusResponse(BaseModel):
    """Status response."""
    status: str
    device: str
    memory_allocated_mb: float
    message: str


# ============================================================================
# FastAPI Application
# ============================================================================

app = FastAPI(
    title="Stable Video Diffusion API",
    description="REST API for image-to-video generation using Stable Video Diffusion",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance
pipeline: Optional[SVDPipeline] = None
outputs_dir = "outputs"
os.makedirs(outputs_dir, exist_ok=True)


# ============================================================================
# Initialization and Shutdown
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize pipeline on startup."""
    global pipeline
    logger.info("🚀 Starting SVD API...")
    try:
        pipeline = SVDOptimizedPipeline(
            enable_cpu_offload=True,
            enable_sequential_cpu_offload=False,
        )
        pipeline.load_model()
        logger.info("✓ Pipeline loaded successfully")
    except Exception as e:
        logger.error(f"✗ Failed to load pipeline: {e}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    global pipeline
    logger.info("🛑 Shutting down...")
    if pipeline:
        pipeline.unload_model()
    logger.info("✓ Graceful shutdown complete")


# ============================================================================
# Health and Status Endpoints
# ============================================================================

@app.get("/", tags=["Health"])
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Stable Video Diffusion API",
        "version": "1.0.0",
        "docs": "/docs",
        "status": "running"
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint."""
    if pipeline is None or not pipeline.model_loaded:
        raise HTTPException(
            status_code=503,
            detail="Pipeline not initialized"
        )
    
    return JSONResponse(
        status_code=200,
        content={"status": "healthy", "message": "API is running"}
    )


@app.get("/status", response_model=StatusResponse, tags=["Health"])
async def get_status():
    """Get API and model status."""
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Pipeline not initialized"
        )
    
    stats = pipeline.get_memory_stats()
    
    return StatusResponse(
        status="ready" if pipeline.model_loaded else "loading",
        device=stats.get("device", "unknown"),
        memory_allocated_mb=stats.get("gpu_allocated_mb", 0),
        message="Model loaded and ready" if pipeline.model_loaded else "Model loading..."
    )


# ============================================================================
# Video Generation Endpoints
# ============================================================================

@app.post("/generate-video", response_model=GenerationResponse, tags=["Generation"])
async def generate_video(
    image: UploadFile = File(..., description="Input image file (JPG/PNG)"),
    params: GenerationParams = GenerationParams(),
    background_tasks: BackgroundTasks = BackgroundTasks(),
):
    """
    Generate video from image using Stable Video Diffusion.
    
    **Parameters:**
    - **image**: Input image file (required)
    - **num_frames**: Number of frames to generate (8-25)
    - **num_inference_steps**: Number of inference steps (15-50)
    - **fps**: Output video frames per second
    - **guidance_scale**: Classifier-free guidance scale
    - **noise_aug_strength**: Noise augmentation strength
    - **seed**: Random seed for reproducibility
    
    **Returns:**
    - **video_url**: URL to download generated video
    - **num_frames**: Number of frames in video
    - **generation_time**: Time taken in seconds
    """
    
    if pipeline is None or not pipeline.model_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Try again in a moment."
        )
    
    # Validate image format
    if not image.filename.lower().endswith((".jpg", ".jpeg", ".png")):
        raise HTTPException(
            status_code=400,
            detail="Invalid image format. Please upload JPG or PNG."
        )
    
    try:
        import time
        start_time = time.time()
        
        # Save uploaded image temporarily
        temp_image_path = f"/tmp/{image.filename}"
        os.makedirs(os.path.dirname(temp_image_path), exist_ok=True)
        
        contents = await image.read()
        with open(temp_image_path, "wb") as f:
            f.write(contents)
        
        logger.info(f"📸 Processing image: {image.filename}")
        
        # Load image
        pil_image = load_image(temp_image_path)
        
        logger.info(f"🎬 Generating video with params: {params}")
        
        # Generate video
        video_tensor, frames = pipeline.generate_video(
            image=pil_image,
            num_frames=params.num_frames,
            num_inference_steps=params.num_inference_steps,
            fps=params.fps,
            guidance_scale=params.guidance_scale,
            noise_aug_strength=params.noise_aug_strength,
            seed=params.seed,
        )
        
        # Save video
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_filename = f"video_{timestamp}.mp4"
        video_path = os.path.join(outputs_dir, video_filename)
        
        save_frames_to_video(frames, video_path, fps=params.fps)
        
        generation_time = time.time() - start_time
        
        logger.info(f"✓ Video generated in {generation_time:.2f}s")
        
        # Cleanup temp files
        background_tasks.add_task(os.remove, temp_image_path)
        
        return GenerationResponse(
            status="success",
            video_url=f"/videos/{video_filename}",
            num_frames=len(frames),
            fps=params.fps,
            generation_time=generation_time,
            device=pipeline.device,
            message="Video generated successfully"
        )
    
    except Exception as e:
        logger.error(f"❌ Generation failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Generation failed: {str(e)}"
        )


@app.get("/videos/{filename}", tags=["Output"])
async def download_video(filename: str):
    """
    Download generated video file.
    
    **Parameters:**
    - **filename**: Name of the video file to download
    """
    video_path = os.path.join(outputs_dir, filename)
    
    if not os.path.exists(video_path):
        raise HTTPException(
            status_code=404,
            detail="Video file not found"
        )
    
    return FileResponse(
        path=video_path,
        filename=filename,
        media_type="video/mp4"
    )


@app.delete("/videos/{filename}", tags=["Output"])
async def delete_video(filename: str):
    """Delete generated video file."""
    video_path = os.path.join(outputs_dir, filename)
    
    if not os.path.exists(video_path):
        raise HTTPException(
            status_code=404,
            detail="Video file not found"
        )
    
    try:
        os.remove(video_path)
        logger.info(f"🗑️  Deleted: {filename}")
        return {"status": "deleted", "filename": filename}
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete file: {str(e)}"
        )


# ============================================================================
# Batch Generation Endpoints (Optional)
# ============================================================================

@app.post("/batch-generate", tags=["Batch"])
async def batch_generate(
    images: list[UploadFile] = File(...),
    params: GenerationParams = GenerationParams(),
):
    """
    Generate videos from multiple images.
    
    **Note:** This endpoint processes images sequentially to manage memory.
    """
    
    if pipeline is None or not pipeline.model_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )
    
    results = []
    
    try:
        for i, image in enumerate(images):
            logger.info(f"[{i+1}/{len(images)}] Processing {image.filename}")
            
            # Save temporary image
            temp_path = f"/tmp/{image.filename}"
            contents = await image.read()
            with open(temp_path, "wb") as f:
                f.write(contents)
            
            # Generate
            pil_image = load_image(temp_path)
            video_tensor, frames = pipeline.generate_video(
                image=pil_image,
                num_frames=params.num_frames,
                num_inference_steps=params.num_inference_steps,
                fps=params.fps,
                guidance_scale=params.guidance_scale,
            )
            
            # Save video
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            video_filename = f"batch_{i}_{timestamp}.mp4"
            video_path = os.path.join(outputs_dir, video_filename)
            save_frames_to_video(frames, video_path, fps=params.fps)
            
            results.append({
                "input": image.filename,
                "video_url": f"/videos/{video_filename}",
                "num_frames": len(frames)
            })
            
            # Cleanup
            os.remove(temp_path)
        
        return {
            "status": "success",
            "total": len(images),
            "results": results
        }
    
    except Exception as e:
        logger.error(f"❌ Batch generation failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Batch generation failed: {str(e)}"
        )


# ============================================================================
# Error Handlers
# ============================================================================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"🚨 Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )


# ============================================================================
# Uvicorn Configuration
# ============================================================================

def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    reload: bool = False,
):
    """Run the FastAPI server."""
    uvicorn.run(
        "api.app:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info"
    )


if __name__ == "__main__":
    run_server()
