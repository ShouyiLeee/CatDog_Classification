"""Pydantic request/response schemas."""
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    """Single image prediction response."""
    prediction: str = Field(..., description="Predicted class: 'cat' or 'dog'")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score [0, 1]")
    probabilities: Dict[str, float] = Field(..., description="Class probability distribution")
    inference_time_ms: float = Field(..., description="Model inference time in milliseconds")
    model_version: str = Field(..., description="Model version identifier")
    is_confident: bool = Field(..., description="True if confidence >= threshold")

    model_config = {"json_schema_extra": {
        "example": {
            "prediction": "cat",
            "confidence": 0.97,
            "probabilities": {"cat": 0.97, "dog": 0.03},
            "inference_time_ms": 12.5,
            "model_version": "1.0.0",
            "is_confident": True
        }
    }}


class BatchPredictionItem(BaseModel):
    filename: str
    prediction: str
    confidence: float
    probabilities: Dict[str, float]
    error: Optional[str] = None


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""
    results: List[BatchPredictionItem]
    total: int
    successful: int
    failed: int
    total_inference_time_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    model_version: str


class ModelInfoResponse(BaseModel):
    model_name: str = "EfficientNet-B0"
    model_version: str
    backbone: str = "efficientnet_b0"
    num_classes: int = 2
    class_names: List[str]
    input_size: List[int] = [3, 224, 224]
    parameters_total: int
    parameters_trainable: int
    device: str
