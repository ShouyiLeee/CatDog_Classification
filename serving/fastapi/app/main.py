"""
CatDog Classification FastAPI application.

Endpoints:
    POST /api/v1/predict         - Single image prediction
    POST /api/v1/predict/batch   - Batch image prediction
    GET  /api/v1/health          - Health check
    GET  /api/v1/model/info      - Model metadata
    GET  /metrics                - Prometheus metrics (if enabled)
    GET  /                       - Redirect to docs
"""
import io
import time
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from loguru import logger
from PIL import Image

from .config import settings
from .inference import get_engine, InferenceEngine
from .schemas import (
    BatchPredictionItem,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, release on shutdown."""
    engine = get_engine()
    try:
        engine.load()
        logger.info("Model loaded. API ready.")
    except FileNotFoundError as e:
        logger.warning(f"Model file not found: {e}. Endpoints will return 503 until model is loaded.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title=settings.API_TITLE,
    version=settings.API_VERSION,
    description="""
## CatDog Classification API

A production-ready REST API for binary cat/dog image classification using **EfficientNet-B0**.

### Features
- Single & batch image inference
- Confidence scores and class probabilities
- Prometheus metrics
- Health checks

### Quick Start
```bash
curl -X POST "http://localhost:8000/api/v1/predict" \\
  -H "accept: application/json" \\
  -F "file=@cat.jpg"
```
    """,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Enable Prometheus metrics
if settings.ENABLE_METRICS:
    try:
        from prometheus_fastapi_instrumentator import Instrumentator
        Instrumentator().instrument(app).expose(app, endpoint="/metrics")
    except ImportError:
        logger.warning("prometheus_fastapi_instrumentator not installed. Metrics disabled.")


PREFIX = settings.API_PREFIX


def _validate_image(file: UploadFile) -> None:
    """Validate uploaded file is an image within size limits."""
    allowed_types = {"image/jpeg", "image/png", "image/webp", "image/jpg"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type: {file.content_type}. Allowed: {allowed_types}",
        )


async def _read_image(file: UploadFile) -> Image.Image:
    """Read UploadFile and return PIL Image."""
    _validate_image(file)
    contents = await file.read()
    if len(contents) > settings.MAX_IMAGE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"Image too large. Max: {settings.MAX_IMAGE_SIZE_MB}MB",
        )
    try:
        return Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot decode image: {e}")


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")


@app.get(f"{PREFIX}/health", response_model=HealthResponse, tags=["System"])
async def health_check(engine: InferenceEngine = Depends(get_engine)):
    """
    Health check endpoint.

    Returns 200 if the API is running and model is loaded.
    Returns 503 if the model is not yet loaded.
    """
    if not engine.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return HealthResponse(
        status="healthy",
        model_loaded=engine.is_loaded,
        device=str(engine.device),
        model_version=engine.model_version,
    )


@app.get(f"{PREFIX}/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def model_info(engine: InferenceEngine = Depends(get_engine)):
    """
    Get model metadata and configuration.

    Returns architecture details, input specifications, and parameter counts.
    """
    if not engine.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    info = engine.get_model_info()
    return ModelInfoResponse(**info)


@app.post(
    f"{PREFIX}/predict",
    response_model=PredictionResponse,
    tags=["Inference"],
    summary="Classify a single cat/dog image",
)
async def predict(
    file: UploadFile = File(..., description="JPEG, PNG, or WebP image of a cat or dog"),
    engine: InferenceEngine = Depends(get_engine),
):
    """
    Classify a single image as **cat** or **dog**.

    **Request**: Multipart form upload with one image file.

    **Response**:
    - `prediction`: "cat" or "dog"
    - `confidence`: float [0, 1] -- model's certainty
    - `probabilities`: probability for each class
    - `inference_time_ms`: model latency
    - `is_confident`: true if confidence >= threshold (default 0.5)

    **Accepted formats**: JPEG, PNG, WebP (max 10MB)
    """
    if not engine.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    image = await _read_image(file)
    result = engine.predict_single(image)
    return PredictionResponse(**result)


@app.post(
    f"{PREFIX}/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["Inference"],
    summary="Classify multiple cat/dog images",
)
async def predict_batch(
    files: List[UploadFile] = File(..., description="Multiple image files (max 8)"),
    engine: InferenceEngine = Depends(get_engine),
):
    """
    Classify multiple images in a single request.

    **Max batch size**: 8 images per request (configurable via MAX_BATCH_SIZE).

    **Response**: List of predictions, one per image, plus aggregate stats.
    """
    if not engine.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if len(files) > settings.MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files. Max batch size: {settings.MAX_BATCH_SIZE}",
        )

    t_start = time.perf_counter()
    results = []
    images = []
    errors = []

    for i, f in enumerate(files):
        try:
            img = await _read_image(f)
            images.append((i, f.filename or f"image_{i}", img))
        except HTTPException as e:
            errors.append((i, f.filename or f"image_{i}", str(e.detail)))

    # Batch inference for valid images
    if images:
        preds = engine.predict_batch([img for _, _, img in images])
        for (i, fname, _), pred in zip(images, preds):
            results.append(BatchPredictionItem(filename=fname, **pred))

    for i, fname, err in errors:
        results.append(BatchPredictionItem(
            filename=fname,
            prediction="unknown",
            confidence=0.0,
            probabilities={},
            error=err,
        ))

    total_ms = (time.perf_counter() - t_start) * 1000

    return BatchPredictionResponse(
        results=results,
        total=len(files),
        successful=len(images),
        failed=len(errors),
        total_inference_time_ms=round(total_ms, 2),
    )
