# CatDog Classification

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104%2B-green)
![Docker](https://img.shields.io/badge/Docker-24%2B-blue)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

A production-ready binary image classification system for cats and dogs, built with **EfficientNet-B0** transfer learning and served via **FastAPI** + **TorchServe** in Docker.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        System Architecture                        │
├──────────────────────────────────────────────────────────────────┤
│                                                                   │
│  Client (curl / Python / browser)                                 │
│       │                                                           │
│       ▼  HTTP POST /api/v1/predict                                │
│  ┌────────────────────────────────────────────┐                   │
│  │         FastAPI (port 8000)                │                   │
│  │  ┌─────────────────────────────────────┐  │                   │
│  │  │  InferenceEngine                    │  │                   │
│  │  │  ├── preprocess (PIL -> Tensor)     │  │                   │
│  │  │  ├── forward (TorchScript model)    │  │                   │
│  │  │  └── postprocess (logits -> dict)   │  │                   │
│  │  └─────────────────────────────────────┘  │                   │
│  └────────────────────────────────────────────┘                   │
│       │                                                           │
│       ▼  Optional: proxy to TorchServe                            │
│  ┌────────────────────────────────────────────┐                   │
│  │     TorchServe (port 8080/8081/8082)       │                   │
│  │  ├── model_store/catdog_classifier.mar     │                   │
│  │  └── CatDogHandler (preprocess/infer/post) │                   │
│  └────────────────────────────────────────────┘                   │
│                                                                   │
│  ┌────────────┐    ┌─────────────┐                               │
│  │ Prometheus │    │   Grafana   │                               │
│  │  (9090)    │───>│   (3000)    │                               │
│  └────────────┘    └─────────────┘                               │
│                                                                   │
└──────────────────────────────────────────────────────────────────┘
```

---

## Quick Start (5 Minutes)

### Option A: Docker Compose (recommended)

```bash
# 1. Clone the repository
git clone https://github.com/yourname/CatDog_Classification.git
cd CatDog_Classification

# 2. Download data and train model (requires Python + dependencies)
pip install -r requirements.txt
python src/data/download.py
python src/train.py --epochs 20 --batch-size 32
python src/export.py --checkpoint models/checkpoints/best_model.pth

# 3. Start all services
docker-compose up -d

# 4. Test the API
curl -X POST "http://localhost:8000/api/v1/predict" \
  -F "file=@data/processed/test/cat/Abyssinian_1.jpg"
```

### Option B: Local Python

```bash
# Install dependencies
pip install -r requirements.txt

# Download data + train
python src/data/download.py
python src/train.py --epochs 20

# Export model
python src/export.py --checkpoint models/checkpoints/best_model.pth

# Serve
uvicorn serving.fastapi.app.main:app --port 8000 --reload

# Predict
curl -X POST "http://localhost:8000/api/v1/predict" \
  -F "file=@my_cat_photo.jpg"
```

---

## Full Training Guide

### 1. Dataset

The project uses the **Oxford-IIIT Pet Dataset** (Parkhi et al., 2012):
- 7,390 images across 37 breeds (12 cat, 25 dog)
- Automatic download via `torchvision.datasets.OxfordIIITPet`
- Organized into binary classes: `cat` (0) and `dog` (1)

```bash
# Download and organize
python src/data/download.py --raw-dir data/raw --processed-dir data/processed

# Check class distribution
python -c "
from src.data.dataset import CatDogDataset
ds = CatDogDataset('data/processed/train')
print(ds.class_counts)
"
```

### 2. Training

```bash
# Standard training (20 epochs, freeze 5, then fine-tune)
python src/train.py \
  --data-dir data/processed \
  --checkpoint-dir models/checkpoints \
  --epochs 20 \
  --batch-size 32 \
  --lr 1e-3 \
  --weight-decay 1e-4 \
  --freeze-epochs 5 \
  --num-workers 4

# Resume from checkpoint
python src/train.py \
  --data-dir data/processed \
  --resume \
  --resume-from models/checkpoints/best_model.pth \
  --epochs 30
```

**Training output**:
```
Epoch   1/20 | Train loss=0.5821 acc=0.7234 | Val loss=0.3102 acc=0.8941 | F1=0.8867 | LR=2.00e-04 | 47.3s
  Saved best model (val_acc=0.8941)
Epoch   2/20 | Train loss=0.3981 acc=0.8756 | Val loss=0.2143 acc=0.9203 | F1=0.9145 | LR=4.00e-04 | 46.1s
  Saved best model (val_acc=0.9203)
...
Epoch  20/20 | Train loss=0.1523 acc=0.9489 | Val loss=0.1312 acc=0.9534 | F1=0.9521 | LR=1.00e-06 | 48.2s
Training complete. Best val accuracy: 0.9534
Test accuracy: 0.9489 | F1: 0.9476
```

### 3. Model Export

```bash
# Export to TorchScript + ONNX
python src/export.py \
  --checkpoint models/checkpoints/best_model.pth \
  --output-dir models/exported \
  --format all

# TorchScript only
python src/export.py --checkpoint models/checkpoints/best_model.pth --format torchscript

# ONNX only
python src/export.py --checkpoint models/checkpoints/best_model.pth --format onnx
```

### 4. Package for TorchServe

```bash
# Requires torch-model-archiver: pip install torchserve torch-model-archiver
python scripts/package_torchserve.py \
  --model-path models/exported/model.pt \
  --handler serving/torchserve/handler.py \
  --output-dir serving/torchserve/model_store
```

---

## Serving Options

### Option 1: FastAPI (direct PyTorch inference)

```bash
uvicorn serving.fastapi.app.main:app --host 0.0.0.0 --port 8000

# With multiple workers (production)
gunicorn serving.fastapi.app.main:app \
  -w 4 -k uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000
```

### Option 2: TorchServe

```bash
torchserve --start \
  --ncs \
  --model-store serving/torchserve/model_store \
  --models catdog=catdog_classifier.mar \
  --ts-config serving/torchserve/config.properties
```

### Option 3: Full Stack (Docker Compose)

```bash
docker-compose up -d  # FastAPI + TorchServe + Prometheus + Grafana
```

---

## API Usage Examples

### Single Image Prediction

```bash
# curl
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "accept: application/json" \
  -F "file=@cat.jpg"

# Response:
# {
#   "prediction": "cat",
#   "confidence": 0.9734,
#   "probabilities": {"cat": 0.9734, "dog": 0.0266},
#   "inference_time_ms": 12.47,
#   "model_version": "1.0.0",
#   "is_confident": true
# }
```

### Batch Prediction

```bash
curl -X POST "http://localhost:8000/api/v1/predict/batch" \
  -F "files=@cat1.jpg" \
  -F "files=@dog1.jpg"
```

### Python Example

```python
import httpx

with httpx.Client() as client:
    # Single
    with open("cat.jpg", "rb") as f:
        resp = client.post(
            "http://localhost:8000/api/v1/predict",
            files={"file": ("cat.jpg", f, "image/jpeg")},
        )
    print(resp.json()["prediction"])  # "cat"

    # Health check
    resp = client.get("http://localhost:8000/api/v1/health")
    print(resp.json()["status"])  # "healthy"
```

---

## Project Structure

```
CatDog_Classification/
├── src/                              # Core ML source code
│   ├── __init__.py
│   ├── train.py                      # Training script (EfficientNet-B0)
│   ├── export.py                     # TorchScript + ONNX export
│   ├── data/
│   │   ├── __init__.py
│   │   ├── download.py               # Dataset download (Oxford-IIIT Pet)
│   │   └── dataset.py                # PyTorch Dataset + DataLoader builders
│   ├── models/
│   │   ├── __init__.py
│   │   └── classifier.py             # CatDogClassifier (EfficientNet-B0)
│   └── utils/
│       ├── __init__.py
│       └── metrics.py                # Accuracy, F1, AUC computation
│
├── serving/
│   ├── fastapi/
│   │   ├── Dockerfile
│   │   ├── requirements.txt
│   │   └── app/
│   │       ├── __init__.py
│   │       ├── main.py               # FastAPI app + endpoints
│   │       ├── config.py             # Settings via pydantic-settings
│   │       ├── inference.py          # InferenceEngine (TorchScript loader)
│   │       └── schemas.py            # Pydantic request/response models
│   └── torchserve/
│       ├── Dockerfile
│       ├── handler.py                # TorchServe custom handler
│       ├── config.properties         # TorchServe server configuration
│       └── model_store/              # .mar archives go here
│
├── scripts/
│   └── package_torchserve.py         # Creates .mar archive
│
├── tests/
│   ├── __init__.py
│   ├── test_api.py                   # FastAPI endpoint tests
│   └── test_model.py                 # Model architecture tests
│
├── docs/
│   ├── api.md                        # Full API reference
│   ├── workflow.md                   # ML pipeline documentation
│   └── deployment.md                 # Deployment guide
│
├── monitoring/
│   └── prometheus.yml                # Prometheus scrape config
│
├── data/
│   └── .gitkeep                      # Placeholder (data not committed)
│
├── models/
│   └── .gitkeep                      # Placeholder (weights not committed)
│
├── docker-compose.yml                # Multi-service orchestration
├── Makefile                          # Convenience commands
├── requirements.txt                  # Python dependencies
├── .gitignore
└── README.md
```

---

## Performance Benchmarks

Expected performance on Oxford-IIIT Pet Dataset (binary cat/dog split):

| Metric | Value |
|--------|-------|
| Test Accuracy | ~93-96% |
| F1 Score | ~93-96% |
| AUC-ROC | ~0.97-0.99 |
| Parameters (total) | ~5.3M |
| Model size (TorchScript) | ~21MB |
| Inference latency (CPU, batch=1) | ~15-40ms |
| Inference latency (GPU, batch=1) | ~3-8ms |
| Inference latency (GPU, batch=8) | ~5-12ms |

Benchmarks measured on:
- **CPU**: Intel Core i7-12700K
- **GPU**: NVIDIA RTX 3080

---

## Testing

```bash
# Run all tests
pytest tests/ -v --cov=src --cov=serving --cov-report=html

# Run only API tests
pytest tests/test_api.py -v

# Run only model tests
pytest tests/test_model.py -v

# Show coverage report
open htmlcov/index.html
```

---

## Makefile Commands

```bash
make help              # Show all available commands
make install           # Install dependencies
make download-data     # Download Oxford-IIIT Pet dataset
make train             # Train EfficientNet-B0 (20 epochs)
make export            # Export to TorchScript + ONNX
make package-torchserve # Package .mar archive
make serve             # Start FastAPI dev server
make serve-torchserve  # Start TorchServe
make docker-build      # Build Docker images
make docker-up         # Start all services (detached)
make docker-down       # Stop all services
make test              # Run pytest suite
make lint              # Run ruff + black check
make clean             # Remove .pyc, __pycache__, coverage
```

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Make changes following the project code standards
4. Write or update tests for changed code
5. Ensure all tests pass: `pytest tests/`
6. Lint your code: `ruff check . && black --check .`
7. Commit with a descriptive message: `git commit -m "feat(model): add TTA support"`
8. Push and open a pull request

### Code Standards

- Python style: **black** (line length 100), **ruff** for linting
- Type hints required on all public functions
- Docstrings on all public classes and functions
- Minimum 80% test coverage

---

## License

This project is licensed under the MIT License.

---

## References

- **EfficientNet**: Tan & Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks", ICML 2019
- **Oxford-IIIT Pet Dataset**: Parkhi et al., "Cats and Dogs", CVPR 2012
- **TorchServe**: https://pytorch.org/serve/
- **FastAPI**: https://fastapi.tiangolo.com/
