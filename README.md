# 🎬 Stable Video Diffusion (SVD) - Hardware-Adaptive Pipeline

A production-ready, hardware-adaptive system for **Stable Video Diffusion (SVD)**. This project automatically optimizes its configuration based on detected GPU VRAM to provide the best image-to-video generation experience across different hardware tiers.

---

## 🚀 Key Features

- 🧠 **Automatic VRAM Detection**: Detects GPU memory at runtime and selects the optimal profile.
- ⚡ **Adaptive Profiles**: 
  - **LOW_VRAM (<= 6GB)**: Maximum optimization using sequential CPU offloading and frame chunking.
  - **HIGH_VRAM (>= 12GB)**: Full GPU acceleration for maximum inference speed.
- 🛡️ **Safe Mode (OOM Fallback)**: Automatically retries generation with reduced settings if a CUDA Out-of-Memory error occurs.
- 📦 **Smart Frame Chunking**: Uses `decode_chunk_size` to process frames in batches, preventing crashes during video decoding.
- 🖼️ **Adaptive Resizing**: Automatically scales input images to fit within hardware-safe resolution limits.

---

## 📋 Requirements

- **GPU**: NVIDIA GPU (RTX 3050, 4060, 3090, A100, etc.)
- **Python**: 3.9+
- **CUDA**: 11.8+
- **Disk Space**: ~10GB for model weights

---

## 🛠️ Installation

```bash
# Clone the repository
git clone <repo-url>
cd Diffusion

# Install dependencies
pip install -r requirements.txt

# Recommended: Enable xFormers for better memory efficiency
pip install xformers
```

---

## 💻 Usage

### Command Line Interface (CLI)

The CLI supports an automatic profile detection mode by default.

```bash
# Basic usage (auto-detect hardware)
python app/main.py --image inputs/sample.jpg --output outputs/result.mp4

# Force Low VRAM mode (for machines with 4-6GB VRAM)
python app/main.py --image inputs/sample.jpg --profile low

# High Quality mode (for machines with >= 12GB VRAM)
python app/main.py --image inputs/sample.jpg --profile high --frames 25 --steps 30
```

### Parameters

| Argument | Description | Default |
| :--- | :--- | :--- |
| `--image` | Path to input image (Required) | - |
| `--profile` | `auto`, `low`, or `high` | `auto` |
| `--frames` | Number of frames (Clamped by profile) | `25` |
| `--steps` | Denoising steps (Clamped by profile) | `30` |
| `--seed` | Random seed for reproducibility | `None` |
| `--output` | Path to save output video | `output.mp4` |

---

## 🔍 Optimization Profiles

The system uses two pre-defined profiles to ensure stability:

### 🔵 LOW_VRAM Profile
Optimized for local consumer GPUs (GTX 1660, RTX 3050, 4050).
- **Optimizations**: Sequential CPU offload, Attention Slicing, Xformers.
- **Limits**: Max frames: 8 | Max resolution: 512px.
- **Chunking**: Processes 1 frame at a time during decoding.

### 🔴 HIGH_VRAM Profile
Optimized for high-end GPUs (RTX 3090, 4090, A100, T4).
- **Optimizations**: Full GPU inference, Xformers.
- **Limits**: Max frames: 25 | Max resolution: 1024px.
- **Chunking**: Processes 4 frames at a time.

---

## 🛡️ OOM Safe Mode (Fallback Mechanism)

This system is designed to be **unbreakable**. If you attempt to generate a high-quality video on weak hardware and trigger a `torch.cuda.OutOfMemoryError`:

1. The system catches the error.
2. It completely flushes the GPU VRAM.
3. It automatically reloads the pipeline with the **LOW_VRAM** profile.
4. It retries your generation with safe settings.

---

## 📁 Project Structure

```text
Diffusion/
├── app/
│   ├── main.py          # CLI Entry point
│   ├── inference.py     # High-level Adaptive Generator
│   ├── pipeline.py      # Core SVD Pipeline Wrapper
│   ├── vram_utils.py    # Hardware Detection & Profiles
│   └── utils.py         # Image/Video processing helpers
├── inputs/              # Place your input images here
├── outputs/             # Generated videos will be saved here
└── requirements.txt     # Dependencies
```

---

## 📝 License
This project is built upon the Stability AI Stable Video Diffusion model. Please refer to their license for usage terms.

**Created by Antigravity AI Engineer Team**
