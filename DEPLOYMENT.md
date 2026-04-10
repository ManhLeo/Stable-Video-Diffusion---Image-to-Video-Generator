# 🚀 Deployment Guide for Stable Video Diffusion

This guide covers deploying SVD on various platforms and environments.

## Table of Contents

1. [Local Deployment](#local-deployment)
2. [Docker Deployment](#docker-deployment)
3. [Cloud Deployment](#cloud-deployment)
4. [Production Considerations](#production-considerations)

---

## Local Deployment

### Prerequisites

- Python 3.8+
- NVIDIA GPU with CUDA 11.8+ (optional)
- 8GB+ RAM, 4GB+ VRAM (GPU)
- FFmpeg installed

### Steps

1. **Clone/Navigate to project:**
```bash
cd d:\INTERN\IMAGE_VIDEO\Diffusion
```

2. **Create virtual environment:**
```bash
python -m venv venv
source venv/Scripts/activate  # Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Run verification:**
```bash
python tests/verify_setup.py
```

5. **Start service:**

   **CLI:**
   ```bash
   python app/main.py --image input.jpg
   ```

   **Gradio:**
   ```bash
   python api/gradio_app.py
   ```

   **FastAPI:**
   ```bash
   python -m uvicorn api.app:app --port 8000
   ```

---

## Docker Deployment

### Prerequisites

- Docker 20.10+
- Docker Compose 2.0+ (for multi-container)
- NVIDIA Docker Runtime (for GPU support)
- 8GB+ free disk space

### Installation

#### 1. Install NVIDIA Docker Runtime (for GPU)

**Ubuntu/Debian:**
```bash
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | tee /etc/apt/sources.list.d/nvidia-docker.list
apt-get update && apt-get install -y nvidia-docker2
systemctl restart docker
```

**Or verify existing installation:**
```bash
docker run --rm --gpus all nvidia/cuda:11.8.0-runtime-ubuntu22.04 nvidia-smi
```

### Single Container

#### Build image:
```bash
docker build -t svd:latest .
```

#### Run API server:
```bash
docker run -d \
  --name svd-api \
  --gpus all \
  -p 8000:8000 \
  -v $(pwd)/outputs:/app/outputs \
  svd:latest \
  python -m uvicorn api.app:app --host 0.0.0.0 --port 8000
```

#### Run Gradio:
```bash
docker run -d \
  --name svd-gradio \
  --gpus all \
  -p 7860:7860 \
  -v $(pwd)/outputs:/app/outputs \
  svd:latest \
  python api/gradio_app.py --host 0.0.0.0 --port 7860
```

#### Check logs:
```bash
docker logs -f svd-api
```

#### Stop containers:
```bash
docker stop svd-api svd-gradio
docker rm svd-api svd-gradio
```

### Docker Compose (Recommended)

#### Start all services:
```bash
docker-compose up -d
```

Services will start:
- FastAPI: http://localhost:8000/docs
- Gradio: http://localhost:7860

#### View logs:
```bash
docker-compose logs -f svd-api
docker-compose logs -f svd-gradio
```

#### Stop services:
```bash
docker-compose down
```

#### Clean up (remove images):
```bash
docker-compose down --rmi all
```

---

## Cloud Deployment

### AWS EC2 / Lambda

#### EC2 (GPU Instance)

1. **Launch GPU instance** (g4dn.xlarge recommended):
   - AMI: Ubuntu 22.04 LTS with GPU support
   - Instance type: g4dn.xlarge (24GB GPU)
   - Storage: 50GB+ EBS

2. **Setup:**
```bash
# Update system
sudo apt-get update
sudo apt-get upgrade -y

# Install CUDA and dependencies
sudo apt-get install nvidia-cuda-toolkit -y

# Install Docker with GPU support
curl -fsSL https://get.docker.com | sh
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
  sudo tee /etc/apt/sources.list.d/nvidia-docker.list
sudo apt-get update
sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker

# Add user to docker group
sudo usermod -aG docker ubuntu
```

3. **Deploy:**
```bash
git clone <your-repo>
cd Diffusion
docker-compose up -d
```

4. **Access:**
   - API: `http://<ec2-ip>:8000/docs`
   - Gradio: `http://<ec2-ip>:7860`

#### Lambda (Serverless - Limited)

Lambda is not ideal for video generation due to:
- 10GB max package size
- 15-minute timeout limit
- Limited VRAM

**Alternative:** Use Lambda to trigger EC2/SageMaker for actual generation.

### Google Cloud Run

Cloud Run doesn't support GPUs, but you can use **Vertex AI** instead.

### Azure Container Instances

1. **Create container registry:**
```bash
az acr create --resource-group mygroup --name svdregistry --sku Basic
```

2. **Build and push:**
```bash
az acr build --registry svdregistry --image svd:latest .
```

3. **Deploy:**
```bash
az container create \
  --resource-group mygroup \
  --name svd-container \
  --image svdregistry.azurecr.io/svd:latest \
  --ports 8000 7860 \
  --cpu 4 --memory 12 \
  --gpu count=1 type=k80
```

### Hugging Face Spaces

1. Create Space from your repo
2. Choose Docker runtime
3. All dependencies installed automatically
4. Free public hosting!

---

## Production Considerations

### 1. Load Balancing

For multiple replicas:

```yaml
# docker-compose.yml
version: '3.9'

services:
  svd-api-1:
    build: .
    ports:
      - "8001:8000"
    environment:
      - CUDA_VISIBLE_DEVICES=0
    
  svd-api-2:
    build: .
    ports:
      - "8002:8000"
    environment:
      - CUDA_VISIBLE_DEVICES=1

  nginx:
    image: nginx:latest
    ports:
      - "8000:80"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf
    depends_on:
      - svd-api-1
      - svd-api-2
```

### 2. Database Integration

For storing generation history:

```python
# Add to api/app.py
from sqlalchemy import create_engine, Column, String, Integer, DateTime
from sqlalchemy.ext.declarative import declarative_base
from datetime import datetime

Base = declarative_base()

class GenerationJob(Base):
    __tablename__ = "generations"
    
    id = Column(Integer, primary_key=True)
    image_path = Column(String)
    video_path = Column(String)
    parameters = Column(String)  # JSON
    created_at = Column(DateTime, default=datetime.utcnow)
    status = Column(String)  # pending, completed, failed

# SQLite for single machine
engine = create_engine("sqlite:///./generations.db")
Base.metadata.create_all(bind=engine)

# PostgreSQL for production
engine = create_engine(
    "postgresql://user:password@localhost/svd_db"
)
```

### 3. Monitoring & Logging

```python
# Add to pipeline.py
import logging
from pythonjsonlogger import jsonlogger

# JSON logging for ELK/CloudWatch
handler = logging.StreamHandler()
formatter = jsonlogger.JsonFormatter()
handler.setFormatter(formatter)
logger.addHandler(handler)
```

### 4. Rate Limiting

```python
# Add to api/app.py
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

@app.post("/generate-video")
@limiter.limit("5/minute")
async def generate_video(...):
    pass
```

### 5. Authentication

```python
# Add to api/app.py
from fastapi.security import HTTPBearer, HTTPAuthCredentials
from fastapi import Depends, HTTPException

security = HTTPBearer()

async def verify_auth(credentials: HTTPAuthCredentials = Depends(security)):
    if credentials.credentials != os.getenv("API_TOKEN"):
        raise HTTPException(status_code=403, detail="Invalid token")
    return credentials.credentials

@app.post("/generate-video")
async def generate_video(
    ...,
    auth: str = Depends(verify_auth),
):
    pass
```

### 6. Caching

```python
# Cache frequently used model
from functools import lru_cache

@lru_cache(maxsize=1)
def get_pipeline():
    return SVDOptimizedPipeline()
```

### 7. Health Checks & Metrics

```python
# Prometheus metrics
from prometheus_client import Counter, Histogram, generate_latest

generation_count = Counter(
    'generations_total',
    'Total generations',
    ['status']
)

generation_time = Histogram(
    'generation_duration_seconds',
    'Generation time in seconds'
)

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type="text/plain")
```

### 8. Security Best Practices

- ✅ Use environment variables for secrets
- ✅ Validate file sizes (max 50MB images)
- ✅ Scan uploaded files for malware
- ✅ Use HTTPS/TLS in production
- ✅ Implement rate limiting
- ✅ Add authentication/authorization
- ✅ Run containers as non-root user
- ✅ Use secrets management tools (HashiCorp Vault, AWS Secrets Manager)

### 9. Performance Optimization

- Use Redis for caching outputs
- Implement queue system (Celery, RQ) for async jobs
- Use CDN for video delivery
- Implement compression for videos
- Monitor and optimize VRAM usage

### 10. Backup & Disaster Recovery

```bash
# Backup outputs
rsync -av outputs/ remote_server:/backups/svd_outputs/

# Docker volume backup
docker run --rm -v svd_outputs:/data -v /backup:/backup \
  alpine tar czf /backup/outputs.tar.gz -C /data .
```

---

## Troubleshooting

### Docker GPU not recognized

```bash
# Verify NVIDIA Docker setup
docker run --rm --gpus all nvidia/cuda:11.8.0-base nvidia-smi

# If fails, reinstall nvidia-docker2
sudo apt-get install --reinstall nvidia-docker2
sudo systemctl restart docker
```

### Out of Memory in container

```bash
# Increase memory limit
docker run -m 16g ...

# Or in docker-compose
services:
  svd-api:
    deploy:
      resources:
        limits:
          memory: 16G
        reservations:
          memory: 12G
```

### Slow performance

- Check GPU usage: `nvidia-smi`
- Check CPU usage: `top` or `htop`
- Profile code: use `py-spy`
- Reduce batch sizes/frame counts

---

## Summary

| Method | Difficulty | Cost | Speed | Scalability |
|--------|-----------|------|-------|-------------|
| Local | Easy | Free | Depends on hardware | ✗ |
| Docker Local | Medium | Free | Depends on hardware | Limited |
| EC2 | Medium | $$$$ | Fast | ✓ |
| Lambda | Hard | $ | Slow (no GPU) | ✓ |
| HF Spaces | Easy | Free | Medium | Limited |
| Docker Compose | Easy | Depends | Fast | Limited |

For production: **EC2 with Docker Compose** or **Kubernetes** recommended.

