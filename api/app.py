"""
FastAPI application for Stable Video Diffusion video generation.
Provides REST API endpoints for high-performance image-to-video generation.
"""

import os
import logging
import asyncio
from pathlib import Path
from typing import Optional
from datetime import datetime
import time

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

from app.inference import VideoGenerator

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
        default=14,
        ge=14,
        le=25,
        description="Number of frames (14 or 25)"
    )
    num_inference_steps: int = Field(
        default=25,
        ge=20,
        le=35,
        description="Inference steps (20-35, higher=better quality but slower)"
    )
    noise_aug_strength: float = Field(
        default=0.02,
        ge=0.0,
        le=0.1,
        description="Noise augmentation strength (0.02-0.1)"
    )
    seed: Optional[int] = Field(
        default=None,
        description="Random seed (None for random)"
    )


class GenerationResponse(BaseModel):
    """Response from generation endpoint."""
    status: str
    video_url: str
    num_frames: int
    resolution: tuple
    generation_time: float
    device: str
    vram_used_mb: float
    message: str


class StatusResponse(BaseModel):
    """Status response."""
    status: str
    device: str
    vram_used_mb: float
    vram_available_mb: float
    message: str


# ============================================================================
# FastAPI Application
# ============================================================================

app = FastAPI(
    title="Stable Video Diffusion API",
    description="High-performance REST API for image-to-video generation using SVD",
    version="2.0.0",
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
generator: Optional[VideoGenerator] = None
outputs_dir = "outputs"
os.makedirs(outputs_dir, exist_ok=True)


# ============================================================================
# Initialization and Shutdown
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize video generator on startup."""
    global generator
    logger.info("🚀 Starting Stable Video Diffusion API...")
    try:
        generator = VideoGenerator(
            device="cuda",
            enable_optimization=True,
        )
        logger.info("✓ SVD pipeline loaded successfully")
    except Exception as e:
        logger.error(f"✗ Failed to load pipeline: {e}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    global generator
    logger.info("🛑 Shutting down...")
    if generator:
        generator.unload_pipeline()
    logger.info("✓ Graceful shutdown complete")


# ============================================================================
# Health and Status Endpoints
# ============================================================================

@app.get("/", tags=["Health"])
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Stable Video Diffusion API",
        "version": "2.0.0",
        "docs": "/docs",
        "status": "running",
        "performance": "High identity preservation, stable temporal consistency",
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint."""
    if generator is None or generator.pipeline is None:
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
    if generator is None or generator.pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Pipeline not initialized"
        )
    
    stats = generator.get_memory_stats()
    
    return StatusResponse(
        status="ready",
        device=generator.device,
        vram_used_mb=stats.get("gpu_allocated_mb", 0),
        vram_available_mb=stats.get("gpu_free_mb", 0),
        message="Stable Video Diffusion ready for generation"
    )


# ============================================================================
# Model Information Endpoints
# ============================================================================
# Video Generation Endpoints
# ============================================================================

@app.post("/generate-video", response_model=GenerationResponse, tags=["Generation"])
async def generate_video(
    image: UploadFile = File(..., description="Input image file (JPG/PNG)"),
    num_frames: int = Field(default=14, ge=14, le=25),
    num_inference_steps: int = Field(default=25, ge=20, le=35),
    noise_aug_strength: float = Field(default=0.02, ge=0.0, le=0.1),
    seed: Optional[int] = None,
    background_tasks: BackgroundTasks = BackgroundTasks(),
):
    """
    Generate video from image using Stable Video Diffusion.
    
    **Parameters:**
    - **image**: Input image file (required)
    - **num_frames**: Number of frames (14 or 25, default 14)
    - **num_inference_steps**: Denoising steps (20-35, default 25)
    - **noise_aug_strength**: Noise augmentation strength (0.02-0.1, default 0.02)
    - **seed**: Random seed for reproducibility
    
    **Returns:**
    - **video_url**: URL to download generated video
    - **generation_time**: Time taken in seconds
    - **vram_used_mb**: GPU memory used
    """
    
    if generator is None or generator.pipeline is None:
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
        start_time = time.time()
        
        # Save uploaded image temporarily
        temp_image_path = f"temp/{image.filename}"
        os.makedirs(os.path.dirname(temp_image_path), exist_ok=True)
        
        contents = await image.read()
        with open(temp_image_path, "wb") as f:
            f.write(contents)
        
        logger.info(f"📸 Processing image: {image.filename}")
        
        # Generate video
        output_filename = f"video_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        output_path = os.path.join(outputs_dir, output_filename)
        
        output_path, metadata = generator.generate_and_save(
            image=temp_image_path,
            output_path=output_path,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            noise_aug_strength=noise_aug_strength,
            seed=seed,
        )
        
        generation_time = time.time() - start_time
        stats = metadata.get("memory_stats", {})
        
        logger.info(f"✓ Video generated in {generation_time:.2f}s")
        
        # Cleanup temp file
        background_tasks.add_task(os.remove, temp_image_path)
        
        return GenerationResponse(
            status="success",
            video_url=f"/videos/{output_filename}",
            num_frames=metadata["num_frames"],
            resolution=metadata["resolution"],
            generation_time=generation_time,
            device=generator.device,
            vram_used_mb=stats.get("gpu_allocated_mb", 0),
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
# Batch Generation Endpoints
# ============================================================================

@app.post("/batch-generate", tags=["Batch"])
async def batch_generate(
    images: list[UploadFile] = File(...),
    num_frames: int = Field(default=14, ge=14, le=25),
):
    """
    Generate videos from multiple images using Stable Video Diffusion.
    
    **Note:** Sequential processing to manage memory on low-VRAM systems.
    """
    
    if generator is None or generator.pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )
    
    results = []
    
    try:
        for i, image in enumerate(images):
            logger.info(f"[{i+1}/{len(images)}] Processing {image.filename}")
            
            # Save temporary image
            temp_path = f"temp/{image.filename}"
            os.makedirs(os.path.dirname(temp_path), exist_ok=True)
            contents = await image.read()
            with open(temp_path, "wb") as f:
                f.write(contents)
            
            # Generate
            try:
                output_filename = f"batch_{i:03d}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
                output_path = os.path.join(outputs_dir, output_filename)
                
                output_path, metadata = generator.generate_and_save(
                    image=temp_path,
                    prompt=prompt,
                    output_path=output_path,
                    num_frames=num_frames,
                )
                
                results.append({
                    "input": image.filename,
                    "video_url": f"/videos/{output_filename}",
                    "num_frames": metadata["num_frames"],
                    "status": "success"
                })
            except Exception as e:
                logger.error(f"  Failed: {e}")
                results.append({
                    "input": image.filename,
                    "status": "failed",
                    "error": str(e)
                })
            finally:
                # Cleanup
                if os.path.exists(temp_path):
                    os.remove(temp_path)
        
        return {
            "status": "complete",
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



# ============================================================================
# Pydantic Models (already replaced above)
# ============================================================================
# Models defined in the new section


# ============================================================================
# FastAPI Application (already replaced above)
# ============================================================================
# Application defined in new section


# ============================================================================
# Health and Status Endpoints (already replaced above)
# ============================================================================
# Endpoints defined in new section


# ============================================================================
# Video Generation Endpoints (already replaced above)
# ============================================================================
# Endpoints defined in new section
#        )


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
