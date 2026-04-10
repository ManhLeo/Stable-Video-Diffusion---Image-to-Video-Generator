# 🎬 SVD Quick Reference Card

## Setup (first time only)

```bash
# 1. Create environment
python -m venv venv
source venv/Scripts/activate  # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Verify
python tests/verify_setup.py
```

---

## 🚀 Quick Start (Pick One)

### CLI - Fastest
```bash
python app/main.py --image photo.jpg
```

### Gradio - Easiest (Recommended)
```bash
python api/gradio_app.py
# → Open http://localhost:7860
```

### API - Most Flexible
```bash
python -m uvicorn api.app:app --port 8000
# → Open http://localhost:8000/docs
```

---

## 📝 CLI Commands

### Basic
```bash
python app/main.py --image input.jpg --output video.mp4
```

### With Parameters
```bash
python app/main.py --image input.jpg \
    --frames 16 \          # 8-25
    --steps 25 \           # 15-50
    --fps 8 \              # 1-60
    --guidance 7.5 \       # 0-20
    --seed 42
```

### Optimized (Low VRAM)
```bash
python app/main.py --image input.jpg \
    --optimized \          # Aggressive optimization
    --frames 8 \           # Reduce frames
    --steps 20             # Reduce steps
```

### Batch Process
```bash
python app/main.py --batch img1.jpg img2.jpg img3.jpg --output-dir outputs/
```

### Save Frames
```bash
python app/main.py --image input.jpg --save-frames
```

### Get Help
```bash
python app/main.py --help
```

---

## 🐛 Verify Installation

```bash
# Full verification
python tests/verify_setup.py

# Check GPU
python -c "import torch; print(torch.cuda.is_available())"

# Check packages
python -c "import diffusers, fastapi, gradio; print('All OK')"
```

---

## 🧪 Examples

```bash
# Interactive examples
python tests/examples.py

# Then choose 1-8 to run specific example
```

---

## 🐳 Docker

```bash
# Build
docker build -t svd .

# Run API
docker run -d --gpus all -p 8000:8000 svd

# Run with Docker Compose
docker-compose up -d

# View logs
docker-compose logs -f svd-api

# Stop
docker-compose down
```

---

## 🔌 API Usage

### Using Curl
```bash
curl -X POST http://localhost:8000/generate-video \
    -F "image=@input.jpg" \
    -F "params={\"num_frames\":16}" \
    --output video.mp4
```

### Using Python
```python
import requests

response = requests.post(
    "http://localhost:8000/generate-video",
    files={"image": open("input.jpg", "rb")},
    data={"num_frames": 16, "num_inference_steps": 25}
)

with open("video.mp4", "wb") as f:
    f.write(response.content)
```

### Using JavaScript
```javascript
const formData = new FormData();
formData.append("image", imageFile);
formData.append("params", JSON.stringify({
    num_frames: 16,
    num_inference_steps: 25
}));

const response = await fetch(
    "/generate-video",
    { method: "POST", body: formData }
);
const blob = await response.blob();
```

---

## 📊 Parameter Quick Guide

| Parameter | Range | Default | Effect |
|-----------|-------|---------|--------|
| `num_frames` | 8-25 | 16 | Video length (more = slower) |
| `num_inference_steps` | 15-50 | 25 | Quality (more = higher quality) |
| `fps` | 1-60 | 8 | Playback speed |
| `guidance_scale` | 0-20 | 7.5 | How much video follows image |
| `seed` | int or -1 | -1 | Reproducibility (-1 = random) |

**Quick Presets:**
- **Fast**: 8 frames, 15 steps → ~20 seconds
- **Balanced**: 16 frames, 25 steps → ~45 seconds  
- **Quality**: 20 frames, 40 steps → ~90 seconds

---

## 🛠️ Configuration

Edit `configs/config.yaml`:
```yaml
model:
  use_fp16: true  # Use float16 for memory

generation:
  default_num_frames: 16
  default_inference_steps: 25

optimization:
  enable_cpu_offload: true
```

---

## ⚡ Performance Tips

### For Low VRAM (~4GB GPU)
```bash
python app/main.py --image input.jpg --optimized --frames 8
```

### For High Quality
```bash
python app/main.py --image input.jpg --frames 20 --steps 50 --guidance 8.5
```

### For Speed
```bash
python app/main.py --image input.jpg --frames 8 --steps 15 --fp32  # CPU
```

---

## 🔍 Monitoring

### GPU Memory
```bash
# In separate terminal
watch -n 1 nvidia-smi

# Or in Python
python -c "
from app.pipeline import SVDPipeline
p = SVDPipeline()
p.load_model()
print(p.get_memory_stats())
"
```

### Check API Health
```bash
curl http://localhost:8000/health
curl http://localhost:8000/status
```

---

## 🗂️ File Locations

| Item | Location |
|------|----------|
| Config | `configs/config.yaml` |
| Output Videos | `outputs/` |
| Logs | Console output |
| Examples | `tests/examples.py` |
| Model Cache | `~/.cache/huggingface/` |

---

## 🆘 Common Issues

```bash
# CUDA out of memory
→ python app/main.py --optimized --frames 8

# Model won't download
→ pip install huggingface-hub
→ huggingface-cli login

# FFmpeg not found
→ apt-get install ffmpeg  # Linux
→ brew install ffmpeg     # macOS
→ choco install ffmpeg    # Windows

# Very slow
→ Reduce --steps to 15-20
→ Reduce --frames to 8
→ Check GPU: nvidia-smi
```

---

## 📚 Documentation

- 📖 **README.md** - Full usage guide
- 🚀 **DEPLOYMENT.md** - Production deployment
- 🎓 **IMPLEMENTATION_GUIDE.md** - Architecture & design
- 💾 **config.yaml** - Configuration reference

---

## 🎯 One-Liners

```bash
# Generate from image
python app/main.py --image photo.jpg

# Start web interface
python api/gradio_app.py

# Start API server
uvicorn api.app:app --port 8000

# Batch process folder
for f in *.jpg; do python app/main.py --image "$f"; done

# Run in Docker
docker-compose up -d

# Check setup
python tests/verify_setup.py

# Run examples
python tests/examples.py
```

---

## 🔒 Security

```bash
# Set API token
export API_TOKEN="your_secret_token"

# Use HTTPS in production
# Add rate limiting
# Input validation enabled by default
```

---

## 📞 Quick Links

- [Model Card](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid)
- [FastAPI Docs](http://localhost:8000/docs) - When server running
- [Gradio UI](http://localhost:7860) - When server running
- [GitHub Issues](https://github.com/stabilityai/generative-models/issues)

---

**You're ready to generate videos! 🎬**

Need help? Check README.md or DEPLOYMENT.md
