# Deployment Guide

## Table of Contents

1. [Local Development Setup](#local-development-setup)
2. [Environment Variables](#environment-variables)
3. [Docker Compose Deployment](#docker-compose-deployment)
4. [TorchServe Model Registration](#torchserve-model-registration)
5. [Health Checks](#health-checks)
6. [Monitoring with Prometheus and Grafana](#monitoring-with-prometheus-and-grafana)
7. [Production Considerations](#production-considerations)
8. [Troubleshooting](#troubleshooting)

---

## Local Development Setup

### Prerequisites

- Python 3.10 or 3.11
- pip or conda
- (Optional) NVIDIA GPU with CUDA 11.8+
- (Optional) Docker 24+ and Docker Compose v2

### Step 1: Clone and Install

```bash
git clone https://github.com/yourname/CatDog_Classification.git
cd CatDog_Classification

pip install -r requirements.txt
```

### Step 2: Download and Prepare Data

```bash
# Download Oxford-IIIT Pet Dataset (~750MB)
python src/data/download.py

# This creates:
# data/raw/oxford-iiit-pet/images/   (~7,390 images)
# data/processed/train/cat/          (~2,200 images)
# data/processed/train/dog/          (~2,800 images)
# data/processed/val/cat/            (~380 images)
# data/processed/val/dog/            (~500 images)
# data/processed/test/cat/           (~1,175 images)
# data/processed/test/dog/           (~1,686 images)
```

### Step 3: Train the Model

```bash
# Full training (20 epochs, ~15 min on CPU, ~3 min on GPU)
python src/train.py \
  --data-dir data/processed \
  --checkpoint-dir models/checkpoints \
  --epochs 20 \
  --batch-size 32 \
  --lr 1e-3 \
  --freeze-epochs 5

# Monitor progress in terminal:
# Epoch  1/20 | Train loss=0.5821 acc=0.7234 | Val loss=0.3102 acc=0.8941 | ...
```

### Step 4: Export the Model

```bash
python src/export.py \
  --checkpoint models/checkpoints/best_model.pth \
  --output-dir models/exported \
  --format all

# Output:
# models/exported/model.pt      (TorchScript, ~21MB)
# models/exported/model.onnx    (ONNX, ~21MB)
```

### Step 5: Start the API

```bash
uvicorn serving.fastapi.app.main:app \
  --host 0.0.0.0 \
  --port 8000 \
  --reload

# API available at: http://localhost:8000
# Docs at:          http://localhost:8000/docs
```

### Step 6: Test the API

```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -F "file=@data/processed/test/cat/Abyssinian_1.jpg"
```

---

## Environment Variables

Create a `.env` file in the project root (never commit this file):

```bash
cp .env.example .env
```

### Full Variable Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `models/exported/model.pt` | Path to TorchScript model file |
| `MODEL_VERSION` | `1.0.0` | Model version string returned in API responses |
| `CLASS_NAMES` | `["cat", "dog"]` | JSON list of class names |
| `IMAGE_SIZE` | `224` | Input image resolution (pixels) |
| `CONFIDENCE_THRESHOLD` | `0.5` | Minimum confidence for `is_confident=true` |
| `TORCHSERVE_HOST` | `localhost` | TorchServe hostname (used when USE_TORCHSERVE=true) |
| `TORCHSERVE_PORT` | `8080` | TorchServe inference port |
| `TORCHSERVE_MANAGEMENT_PORT` | `8081` | TorchServe management port |
| `USE_TORCHSERVE` | `false` | Route inference to TorchServe instead of direct PyTorch |
| `API_TITLE` | `CatDog Classification API` | OpenAPI title |
| `API_VERSION` | `v1` | API version |
| `API_PREFIX` | `/api/v1` | URL prefix for all endpoints |
| `DEBUG` | `false` | Enable FastAPI debug mode |
| `ALLOWED_ORIGINS` | `["*"]` | CORS allowed origins |
| `MAX_BATCH_SIZE` | `8` | Maximum images per batch request |
| `MAX_IMAGE_SIZE_MB` | `10.0` | Maximum upload file size in MB |
| `DEVICE` | `auto` | Inference device: `auto`, `cpu`, or `cuda` |
| `ENABLE_METRICS` | `true` | Enable Prometheus metrics endpoint |

### Example `.env` for production

```bash
MODEL_PATH=/app/models/exported/model.pt
MODEL_VERSION=1.2.0
CONFIDENCE_THRESHOLD=0.7
DEVICE=cuda
MAX_BATCH_SIZE=16
MAX_IMAGE_SIZE_MB=5.0
ALLOWED_ORIGINS=["https://yourdomain.com"]
ENABLE_METRICS=true
DEBUG=false
```

---

## Docker Compose Deployment

### Prerequisites

- Docker 24+
- Docker Compose v2 (`docker compose` command)

### Step 1: Build Images

```bash
# Build all service images
docker-compose build

# Build individual services
docker-compose build fastapi
docker-compose build torchserve
```

### Step 2: Ensure Exported Model Exists

The FastAPI service mounts `./models/exported` as a read-only volume.
The model file must exist before starting containers:

```bash
ls models/exported/model.pt   # Must exist
```

### Step 3: Start All Services

```bash
# Start in background
docker-compose up -d

# Watch logs
docker-compose logs -f fastapi

# Check status
docker-compose ps
```

Expected output:
```
NAME                 STATUS          PORTS
catdog-fastapi       Up (healthy)    0.0.0.0:8000->8000/tcp
catdog-torchserve    Up (healthy)    0.0.0.0:8080->8080/tcp, 0.0.0.0:8081->8081/tcp
catdog-prometheus    Up              0.0.0.0:9090->9090/tcp
catdog-grafana       Up              0.0.0.0:3000->3000/tcp
```

### Step 4: Verify Deployment

```bash
# FastAPI health
curl http://localhost:8000/api/v1/health

# TorchServe models list
curl http://localhost:8081/models

# Prometheus targets
curl http://localhost:9090/api/v1/targets
```

### Step 5: Stop Services

```bash
docker-compose down

# Remove volumes too (Grafana data)
docker-compose down -v
```

### Service Architecture in Docker

```
Host
 ├── :8000  ──>  catdog-fastapi   (FastAPI + uvicorn)
 ├── :8080  ──>  catdog-torchserve (TorchServe inference)
 ├── :8081  ──>  catdog-torchserve (TorchServe management)
 ├── :8082  ──>  catdog-torchserve (TorchServe metrics)
 ├── :9090  ──>  catdog-prometheus
 └── :3000  ──>  catdog-grafana

Internal network: catdog-net (bridge)
  fastapi -> torchserve (when USE_TORCHSERVE=true)
  prometheus -> fastapi:8000/metrics
  prometheus -> torchserve:8082/metrics
```

---

## TorchServe Model Registration

### Method 1: Auto-load (recommended)

The `config.properties` file includes `load_models=catdog_classifier.mar`.
TorchServe automatically loads the `.mar` on startup if it is present in
the model store directory.

### Method 2: Management API

```bash
# Register model
curl -X POST "http://localhost:8081/models" \
  --data-urlencode "model_name=catdog_classifier" \
  --data-urlencode "url=catdog_classifier.mar" \
  --data-urlencode "initial_workers=1" \
  --data-urlencode "synchronous=true"

# Verify registration
curl "http://localhost:8081/models/catdog_classifier"
```

### Method 3: Startup flag

```bash
torchserve --start \
  --ncs \
  --model-store serving/torchserve/model_store \
  --models catdog_classifier=catdog_classifier.mar \
  --ts-config serving/torchserve/config.properties
```

### Scale Workers for Higher Throughput

```bash
# Scale to 4 workers
curl -X PUT "http://localhost:8081/models/catdog_classifier" \
  -d "min_worker=2&max_worker=4"
```

---

## Health Checks

### FastAPI Health Check

Endpoint: `GET /api/v1/health`

Returns:
- `200 OK` when model is loaded and API is ready
- `503 Service Unavailable` when model is still loading

Docker health check (configured in docker-compose.yml):
```yaml
healthcheck:
  test: ["CMD", "curl", "-f", "http://localhost:8000/api/v1/health"]
  interval: 30s
  timeout: 10s
  retries: 3
  start_period: 15s
```

### TorchServe Health Check

Endpoint: `GET http://localhost:8081/models`

Returns JSON list of registered models. Empty list `{}` means no models loaded.

### Kubernetes Liveness / Readiness Probes

```yaml
livenessProbe:
  httpGet:
    path: /api/v1/health
    port: 8000
  initialDelaySeconds: 30
  periodSeconds: 30
  failureThreshold: 3

readinessProbe:
  httpGet:
    path: /api/v1/health
    port: 8000
  initialDelaySeconds: 10
  periodSeconds: 10
  failureThreshold: 3
```

---

## Monitoring with Prometheus and Grafana

### Prometheus Configuration

Prometheus scrapes metrics from:
- FastAPI at `http://fastapi:8000/metrics` every 15 seconds
- TorchServe at `http://torchserve:8082/metrics` every 15 seconds

Access Prometheus at: `http://localhost:9090`

**Useful queries**:
```promql
# Request rate (requests per second)
rate(http_requests_total{handler="/api/v1/predict"}[5m])

# P95 latency
histogram_quantile(0.95, rate(http_request_duration_seconds_bucket[5m]))

# Error rate
rate(http_requests_total{status=~"5.."}[5m])

# Model inference latency (custom metric if added)
catdog_inference_duration_seconds
```

### Grafana Dashboard Setup

1. Open Grafana: `http://localhost:3000`
2. Login: admin / admin (change on first login)
3. Add Prometheus data source:
   - URL: `http://prometheus:9090`
   - Click "Save & Test"
4. Import a dashboard:
   - Go to Dashboards > Import
   - Use Grafana dashboard ID `11074` (FastAPI Observability)
   - Or import from `monitoring/grafana/dashboard.json` if provided

### Key Metrics to Monitor

| Metric | Alert Threshold | Description |
|--------|----------------|-------------|
| Request rate | < 0 (availability) | Total requests per second |
| P95 latency | > 500ms | 95th percentile response time |
| Error rate | > 1% | 5xx responses / total |
| Model load status | = 0 | Alert if model not loaded |
| Memory usage | > 85% | Container memory pressure |

---

## Production Considerations

### Gunicorn + uvicorn Workers

For CPU production, use multiple workers:

```bash
gunicorn serving.fastapi.app.main:app \
  -w 4 \
  -k uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000 \
  --timeout 60 \
  --graceful-timeout 30 \
  --max-requests 1000 \
  --max-requests-jitter 100
```

### HTTPS / TLS

Use nginx as a reverse proxy for TLS termination:

```nginx
server {
    listen 443 ssl;
    server_name api.yourdomain.com;

    ssl_certificate     /etc/ssl/certs/cert.pem;
    ssl_certificate_key /etc/ssl/private/key.pem;

    location / {
        proxy_pass http://localhost:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        client_max_body_size 10m;
    }
}
```

### GPU Deployment

1. Use CUDA-enabled base image in Dockerfiles:
   ```dockerfile
   FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime
   ```

2. Set environment variable:
   ```bash
   DEVICE=cuda
   ```

3. Run with GPU access:
   ```bash
   docker-compose up -d --gpus all
   ```

### Model Versioning

To deploy a new model version:

1. Train and export the new model:
   ```bash
   python src/train.py --checkpoint-dir models/checkpoints/v2
   python src/export.py --checkpoint models/checkpoints/v2/best_model.pth \
     --output-dir models/exported/v2
   ```

2. Update `MODEL_PATH` and `MODEL_VERSION` in `.env`

3. Restart the FastAPI service:
   ```bash
   docker-compose restart fastapi
   ```

4. For TorchServe, use the management API for zero-downtime updates:
   ```bash
   # Register new version
   curl -X POST "http://localhost:8081/models" \
     --data-urlencode "url=catdog_classifier_v2.mar" \
     --data-urlencode "model_name=catdog_classifier" \
     --data-urlencode "initial_workers=1"

   # Switch default version
   curl -X PUT "http://localhost:8081/models/catdog_classifier/2.0/set-default"

   # Remove old version
   curl -X DELETE "http://localhost:8081/models/catdog_classifier/1.0"
   ```

---

## Troubleshooting

### Model not loading (503 errors)

```bash
# Check if model file exists
ls -la models/exported/model.pt

# Check container logs
docker-compose logs fastapi | grep -i "error\|model"

# Re-export the model
python src/export.py --checkpoint models/checkpoints/best_model.pth
```

### Out of memory during training

```bash
# Reduce batch size
python src/train.py --batch-size 16

# Or use gradient accumulation (manual implementation)
python src/train.py --batch-size 8
```

### CUDA device not found

```bash
# Check PyTorch CUDA availability
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"

# Force CPU
export DEVICE=cpu
```

### TorchServe won't start

```bash
# Check Java is installed
java -version

# Check logs
docker-compose logs torchserve

# Manually verify .mar exists
ls serving/torchserve/model_store/catdog_classifier.mar
```

### Port conflicts

```bash
# Check what's using port 8000
lsof -i :8000

# Change port in docker-compose.yml
ports:
  - "8001:8000"   # host:container
```
