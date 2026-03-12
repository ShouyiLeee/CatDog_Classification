# CatDog Classification API Reference

## Overview

The CatDog Classification API is a RESTful HTTP API built with FastAPI. It exposes inference endpoints for binary cat/dog image classification using a pretrained EfficientNet-B0 model.

**Base URL**: `http://localhost:8000`
**API Prefix**: `/api/v1`
**Interactive Docs**: `http://localhost:8000/docs` (Swagger UI)
**ReDoc**: `http://localhost:8000/redoc`

---

## Authentication

The API does not require authentication by default. For production deployments, add API key validation via a middleware or reverse proxy (e.g., nginx, AWS API Gateway).

---

## Rate Limiting

Rate limiting is not enforced at the application layer by default. For production, configure rate limiting via:
- **nginx**: `limit_req_zone` directive
- **AWS API Gateway**: Usage plans
- **Cloudflare**: Rate limiting rules

Recommended limits:
- Single predict: 60 requests/minute per IP
- Batch predict: 10 requests/minute per IP

---

## Endpoints

### 1. Health Check

```
GET /api/v1/health
```

Returns the operational status of the API and whether the model is loaded.

**Response 200 OK**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cpu",
  "model_version": "1.0.0"
}
```

**Response 503 Service Unavailable** (model not loaded)
```json
{
  "detail": "Model not loaded"
}
```

**curl example**
```bash
curl -X GET "http://localhost:8000/api/v1/health" \
  -H "accept: application/json"
```

**Python httpx example**
```python
import httpx

resp = httpx.get("http://localhost:8000/api/v1/health")
print(resp.json())
# {"status": "healthy", "model_loaded": true, "device": "cpu", "model_version": "1.0.0"}
```

---

### 2. Single Image Prediction

```
POST /api/v1/predict
```

Classifies a single image as **cat** or **dog**.

**Request**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `file` | `UploadFile` | Yes | Image file (JPEG, PNG, WebP). Max 10MB. |

Content-Type: `multipart/form-data`

**Response 200 OK**
```json
{
  "prediction": "cat",
  "confidence": 0.9734,
  "probabilities": {
    "cat": 0.9734,
    "dog": 0.0266
  },
  "inference_time_ms": 12.47,
  "model_version": "1.0.0",
  "is_confident": true
}
```

**Response Fields**

| Field | Type | Description |
|-------|------|-------------|
| `prediction` | `string` | `"cat"` or `"dog"` |
| `confidence` | `float` | Probability of predicted class [0, 1] |
| `probabilities` | `object` | Full probability distribution |
| `inference_time_ms` | `float` | Model forward pass latency in ms |
| `model_version` | `string` | Model version identifier |
| `is_confident` | `bool` | `true` if confidence >= CONFIDENCE_THRESHOLD (default 0.5) |

**curl example**
```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "accept: application/json" \
  -F "file=@/path/to/cat.jpg"
```

**Python httpx example**
```python
import httpx

with open("cat.jpg", "rb") as f:
    resp = httpx.post(
        "http://localhost:8000/api/v1/predict",
        files={"file": ("cat.jpg", f, "image/jpeg")},
    )

result = resp.json()
print(f"Prediction: {result['prediction']} ({result['confidence']:.1%} confidence)")
```

**Python requests example**
```python
import requests

with open("dog.jpg", "rb") as f:
    resp = requests.post(
        "http://localhost:8000/api/v1/predict",
        files={"file": ("dog.jpg", f, "image/jpeg")},
    )

print(resp.json())
```

---

### 3. Batch Image Prediction

```
POST /api/v1/predict/batch
```

Classifies up to 8 images in a single request. More efficient than sequential single predictions.

**Request**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `files` | `List[UploadFile]` | Yes | 1-8 image files. Each max 10MB. |

Content-Type: `multipart/form-data`

**Response 200 OK**
```json
{
  "results": [
    {
      "filename": "cat1.jpg",
      "prediction": "cat",
      "confidence": 0.9812,
      "probabilities": {"cat": 0.9812, "dog": 0.0188},
      "error": null
    },
    {
      "filename": "dog1.jpg",
      "prediction": "dog",
      "confidence": 0.9156,
      "probabilities": {"cat": 0.0844, "dog": 0.9156},
      "error": null
    }
  ],
  "total": 2,
  "successful": 2,
  "failed": 0,
  "total_inference_time_ms": 24.83
}
```

**Response Fields**

| Field | Type | Description |
|-------|------|-------------|
| `results` | `array` | Per-image prediction results |
| `results[].filename` | `string` | Original filename |
| `results[].prediction` | `string` | `"cat"` or `"dog"` |
| `results[].confidence` | `float` | Confidence score |
| `results[].probabilities` | `object` | Full probability distribution |
| `results[].error` | `string\|null` | Error message if this image failed |
| `total` | `int` | Total images submitted |
| `successful` | `int` | Number of successfully processed images |
| `failed` | `int` | Number of failed images |
| `total_inference_time_ms` | `float` | Total request processing time |

**curl example**
```bash
curl -X POST "http://localhost:8000/api/v1/predict/batch" \
  -H "accept: application/json" \
  -F "files=@cat1.jpg" \
  -F "files=@dog1.jpg" \
  -F "files=@cat2.jpg"
```

**Python httpx example**
```python
import httpx

files = [
    ("files", ("cat1.jpg", open("cat1.jpg", "rb"), "image/jpeg")),
    ("files", ("dog1.jpg", open("dog1.jpg", "rb"), "image/jpeg")),
]

resp = httpx.post(
    "http://localhost:8000/api/v1/predict/batch",
    files=files,
)

data = resp.json()
for item in data["results"]:
    print(f"{item['filename']}: {item['prediction']} ({item['confidence']:.1%})")
```

---

### 4. Model Information

```
GET /api/v1/model/info
```

Returns metadata about the loaded model.

**Response 200 OK**
```json
{
  "model_name": "EfficientNet-B0",
  "model_version": "1.0.0",
  "backbone": "efficientnet_b0",
  "num_classes": 2,
  "class_names": ["cat", "dog"],
  "input_size": [3, 224, 224],
  "parameters_total": 5288548,
  "parameters_trainable": 5288548,
  "device": "cpu"
}
```

**curl example**
```bash
curl -X GET "http://localhost:8000/api/v1/model/info" \
  -H "accept: application/json"
```

---

### 5. Prometheus Metrics

```
GET /metrics
```

Returns Prometheus-formatted metrics for monitoring.

**Response** (text/plain)
```
# HELP http_requests_total Total HTTP requests
# TYPE http_requests_total counter
http_requests_total{method="POST",handler="/api/v1/predict",status="2xx"} 142.0

# HELP http_request_duration_seconds HTTP request duration
# TYPE http_request_duration_seconds histogram
http_request_duration_seconds_bucket{le="0.01"} 0.0
http_request_duration_seconds_bucket{le="0.025"} 52.0
http_request_duration_seconds_bucket{le="0.05"} 138.0
```

---

## Error Codes

| HTTP Status | Code | Meaning |
|-------------|------|---------|
| 400 | Bad Request | Malformed request, invalid image data, or undecodable file |
| 400 | Bad Request | Batch size limit exceeded (>8 images) |
| 413 | Request Entity Too Large | Image file exceeds 10MB limit |
| 415 | Unsupported Media Type | File type is not JPEG, PNG, or WebP |
| 422 | Unprocessable Entity | Pydantic validation error (missing required fields) |
| 503 | Service Unavailable | Model not loaded yet (startup in progress) |
| 500 | Internal Server Error | Unexpected inference failure |

**Error response format**
```json
{
  "detail": "Unsupported media type: application/pdf. Allowed: {'image/jpeg', 'image/png', 'image/webp', 'image/jpg'}"
}
```

---

## TorchServe API Reference

TorchServe runs on port 8080 (inference) and 8081 (management).

### Single Inference via TorchServe

```
POST http://localhost:8080/predictions/catdog_classifier
```

**curl example**
```bash
curl -X POST "http://localhost:8080/predictions/catdog_classifier" \
  -T cat.jpg
```

**Response**
```json
{
  "prediction": "cat",
  "confidence": 0.97,
  "probabilities": {"cat": 0.97, "dog": 0.03},
  "model_version": "1.0.0",
  "is_confident": true
}
```

### List Registered Models

```bash
curl "http://localhost:8081/models"
```

### Register a New Model

```bash
curl -X POST "http://localhost:8081/models" \
  --data-urlencode "model_name=catdog_classifier" \
  --data-urlencode "url=catdog_classifier.mar" \
  --data-urlencode "initial_workers=1"
```

### Scale Workers

```bash
curl -X PUT "http://localhost:8081/models/catdog_classifier?min_worker=2&max_worker=4"
```

### Deregister Model

```bash
curl -X DELETE "http://localhost:8081/models/catdog_classifier"
```

### TorchServe Metrics (Prometheus format)

```bash
curl "http://localhost:8082/metrics"
```

---

## SDK Integration Example

### Async Python Client

```python
import asyncio
import httpx
from pathlib import Path


class CatDogClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self._client = httpx.AsyncClient(base_url=base_url, timeout=30.0)

    async def predict(self, image_path: str) -> dict:
        path = Path(image_path)
        with open(path, "rb") as f:
            resp = await self._client.post(
                "/api/v1/predict",
                files={"file": (path.name, f, "image/jpeg")},
            )
        resp.raise_for_status()
        return resp.json()

    async def predict_batch(self, image_paths: list[str]) -> dict:
        files = []
        handles = []
        for p in image_paths:
            f = open(p, "rb")
            handles.append(f)
            files.append(("files", (Path(p).name, f, "image/jpeg")))

        try:
            resp = await self._client.post("/api/v1/predict/batch", files=files)
            resp.raise_for_status()
            return resp.json()
        finally:
            for h in handles:
                h.close()

    async def health(self) -> dict:
        resp = await self._client.get("/api/v1/health")
        resp.raise_for_status()
        return resp.json()

    async def close(self):
        await self._client.aclose()


async def main():
    client = CatDogClient()

    # Single prediction
    result = await client.predict("my_cat.jpg")
    print(f"Single: {result['prediction']} ({result['confidence']:.1%})")

    # Batch prediction
    results = await client.predict_batch(["cat1.jpg", "dog1.jpg", "cat2.jpg"])
    for item in results["results"]:
        print(f"  {item['filename']}: {item['prediction']}")

    await client.close()


asyncio.run(main())
```
