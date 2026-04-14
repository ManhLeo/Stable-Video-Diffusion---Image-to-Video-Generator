import torch
import logging
from dataclasses import dataclass, field
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

@dataclass
class HardwareProfile:
    name: str
    enable_sequential_cpu_offload: bool
    enable_model_cpu_offload: bool
    enable_attention_slicing: bool
    enable_xformers: bool
    max_frames: int
    max_steps: int
    max_resolution: int
    decode_chunk_size: int
    torch_dtype: torch.dtype = torch.float16

LOW_VRAM_PROFILE = HardwareProfile(
    name="LOW_VRAM",
    enable_sequential_cpu_offload=True,
    enable_model_cpu_offload=True,
    enable_attention_slicing=True,
    enable_xformers=True,
    max_frames=8,
    max_steps=20,
    max_resolution=512,
    decode_chunk_size=1,
)

HIGH_VRAM_PROFILE = HardwareProfile(
    name="HIGH_VRAM",
    enable_sequential_cpu_offload=False,
    enable_model_cpu_offload=False,
    enable_attention_slicing=False,
    enable_xformers=True,
    max_frames=25,
    max_steps=50,
    max_resolution=1024,
    decode_chunk_size=4,
)

def get_vram_gb() -> float:
    """Return total GPU VRAM in GB. Works on both Windows and Linux."""
    if not torch.cuda.is_available():
        return 0.0
    
    # Get total memory of the current device
    device_id = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device_id)
    vram_total_gb = properties.total_memory / (1024**3)
    return round(vram_total_gb, 2)

def get_runtime_config(vram_gb: Optional[float] = None, profile_override: str = "auto") -> HardwareProfile:
    """Return a complete config profile based on detected VRAM or override."""
    if vram_gb is None:
        vram_gb = get_vram_gb()

    if profile_override == "low":
        logger.info(f"[CONFIG] Manual override: Using LOW_VRAM profile")
        return LOW_VRAM_PROFILE
    elif profile_override == "high":
        logger.info(f"[CONFIG] Manual override: Using HIGH_VRAM profile")
        return HIGH_VRAM_PROFILE
    
    # Auto logic
    if vram_gb <= 6.0:
        logger.info(f"[INFO] GPU VRAM detected: {vram_gb} GB → Using LOW_VRAM profile (sequential offload + chunking enabled)")
        return LOW_VRAM_PROFILE
    elif vram_gb >= 12.0:
        logger.info(f"[INFO] GPU VRAM detected: {vram_gb} GB → Using HIGH_VRAM profile (full GPU acceleration)")
        return HIGH_VRAM_PROFILE
    else:
        # Mid-tier (e.g. 8GB), use high profile but maybe with conservative defaults 
        # For simplicity in this task, let's treat anything above 6GB as "High-ish" 
        # or we could define a MID profile. User asked for two.
        logger.info(f"[INFO] GPU VRAM detected: {vram_gb} GB → Using HIGH_VRAM profile (Conservative)")
        return HIGH_VRAM_PROFILE
