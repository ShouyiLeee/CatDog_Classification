"""
Integration tests for the FastAPI endpoints.

Run: pytest tests/test_api.py -v
"""
import io
from unittest.mock import MagicMock

import pytest
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image


def create_test_image(color=(200, 100, 50), size=(224, 224)) -> bytes:
    """Create a dummy RGB image as bytes."""
    img = Image.fromarray(np.full((*size, 3), color, dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def mock_engine():
    """Mock InferenceEngine that always returns 'cat' with 0.95 confidence."""
    engine = MagicMock()
    engine.is_loaded = True
    engine.device = "cpu"
    engine.model_version = "1.0.0"
    engine.predict_single.return_value = {
        "prediction": "cat",
        "confidence": 0.95,
        "probabilities": {"cat": 0.95, "dog": 0.05},
        "inference_time_ms": 10.0,
        "model_version": "1.0.0",
        "is_confident": True,
    }
    engine.predict_batch.return_value = [
        {
            "prediction": "dog",
            "confidence": 0.88,
            "probabilities": {"cat": 0.12, "dog": 0.88},
            "inference_time_ms": 8.0,
            "model_version": "1.0.0",
            "is_confident": True,
        }
    ]
    engine.get_model_info.return_value = {
        "model_name": "EfficientNet-B0",
        "model_version": "1.0.0",
        "backbone": "efficientnet_b0",
        "num_classes": 2,
        "class_names": ["cat", "dog"],
        "input_size": [3, 224, 224],
        "device": "cpu",
        "parameters_total": 5288548,
        "parameters_trainable": 5288548,
    }
    return engine


@pytest.fixture
def client(mock_engine):
    from serving.fastapi.app.main import app
    from serving.fastapi.app.inference import get_engine

    app.dependency_overrides[get_engine] = lambda: mock_engine
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


class TestHealthEndpoint:
    def test_health_ok(self, client):
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True

    def test_health_model_not_loaded(self, client, mock_engine):
        mock_engine.is_loaded = False
        resp = client.get("/api/v1/health")
        assert resp.status_code == 503


class TestPredictEndpoint:
    def test_predict_cat(self, client):
        img_bytes = create_test_image()
        resp = client.post(
            "/api/v1/predict",
            files={"file": ("cat.jpg", img_bytes, "image/jpeg")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["prediction"] in ("cat", "dog")
        assert 0.0 <= data["confidence"] <= 1.0
        assert "probabilities" in data
        assert "inference_time_ms" in data
        assert data["model_version"] == "1.0.0"

    def test_predict_invalid_type(self, client):
        resp = client.post(
            "/api/v1/predict",
            files={"file": ("file.pdf", b"fake pdf content", "application/pdf")},
        )
        assert resp.status_code == 415

    def test_predict_returns_probabilities_sum_to_one(self, client):
        img_bytes = create_test_image()
        resp = client.post(
            "/api/v1/predict",
            files={"file": ("img.jpg", img_bytes, "image/jpeg")},
        )
        probs = resp.json()["probabilities"]
        assert abs(sum(probs.values()) - 1.0) < 1e-5


class TestBatchPredictEndpoint:
    def test_batch_predict(self, client, mock_engine):
        mock_engine.predict_batch.return_value = [
            {
                "prediction": "cat",
                "confidence": 0.9,
                "probabilities": {"cat": 0.9, "dog": 0.1},
                "inference_time_ms": 5.0,
                "model_version": "1.0.0",
                "is_confident": True,
            }
        ]
        img_bytes = create_test_image()
        resp = client.post(
            "/api/v1/predict/batch",
            files=[("files", ("img1.jpg", img_bytes, "image/jpeg"))],
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        assert data["successful"] == 1
        assert len(data["results"]) == 1


class TestModelInfoEndpoint:
    def test_model_info(self, client):
        resp = client.get("/api/v1/model/info")
        assert resp.status_code == 200
        data = resp.json()
        assert data["model_name"] == "EfficientNet-B0"
        assert data["num_classes"] == 2
        assert "cat" in data["class_names"]
        assert "dog" in data["class_names"]
