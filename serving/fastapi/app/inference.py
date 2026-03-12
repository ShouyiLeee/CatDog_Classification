"""
Model inference engine for the FastAPI serving layer.
Supports direct PyTorch inference and optional TorchServe proxy.
"""
import io
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from loguru import logger

from .config import settings


class InferenceEngine:
    """
    Wraps a TorchScript model for thread-safe batch inference.

    Responsibilities:
        - Load model from TorchScript file
        - Preprocess PIL Images to normalized tensors
        - Run forward pass (batched or single)
        - Return structured prediction dicts
    """

    def __init__(self):
        self.device = self._resolve_device()
        self.model: Optional[torch.jit.ScriptModule] = None
        self.model_version = settings.MODEL_VERSION
        self.class_names = settings.CLASS_NAMES
        self.image_size = settings.IMAGE_SIZE
        self._is_loaded = False

    @staticmethod
    def _resolve_device() -> torch.device:
        if settings.DEVICE == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(settings.DEVICE)

    def load(self) -> None:
        """Load TorchScript model from disk."""
        model_path = Path(settings.MODEL_PATH)
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        logger.info(f"Loading model from {model_path} on {self.device}")
        self.model = torch.jit.load(str(model_path), map_location=self.device)
        self.model.eval()
        self._is_loaded = True

        # Warm up with a dummy forward pass
        dummy = torch.randn(1, 3, self.image_size, self.image_size, device=self.device)
        with torch.no_grad():
            _ = self.model(dummy)
        logger.info("Model loaded and warmed up.")

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """Preprocess a PIL Image to a normalized tensor."""
        from torchvision import transforms
        transform = transforms.Compose([
            transforms.Resize(int(self.image_size * 1.15)),
            transforms.CenterCrop(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
        return transform(image.convert("RGB"))

    @torch.no_grad()
    def predict_single(self, image: Image.Image) -> Dict:
        """Run inference on a single PIL Image."""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

        t0 = time.perf_counter()
        tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().tolist()
        elapsed_ms = (time.perf_counter() - t0) * 1000

        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])

        return {
            "prediction": self.class_names[pred_idx],
            "confidence": confidence,
            "probabilities": {cls: float(probs[i]) for i, cls in enumerate(self.class_names)},
            "inference_time_ms": round(elapsed_ms, 2),
            "model_version": self.model_version,
            "is_confident": confidence >= settings.CONFIDENCE_THRESHOLD,
        }

    @torch.no_grad()
    def predict_batch(self, images: List[Image.Image]) -> List[Dict]:
        """Run batched inference on multiple PIL Images."""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded.")

        t0 = time.perf_counter()
        tensors = torch.stack([self.preprocess(img) for img in images]).to(self.device)
        logits = self.model(tensors)
        probs_batch = F.softmax(logits, dim=-1).cpu().tolist()
        elapsed_ms = (time.perf_counter() - t0) * 1000

        results = []
        for probs in probs_batch:
            pred_idx = int(np.argmax(probs))
            confidence = float(probs[pred_idx])
            results.append({
                "prediction": self.class_names[pred_idx],
                "confidence": confidence,
                "probabilities": {cls: float(probs[i]) for i, cls in enumerate(self.class_names)},
                "inference_time_ms": round(elapsed_ms / len(images), 2),
                "model_version": self.model_version,
                "is_confident": confidence >= settings.CONFIDENCE_THRESHOLD,
            })
        return results

    def get_model_info(self) -> Dict:
        return {
            "model_name": "EfficientNet-B0",
            "model_version": self.model_version,
            "backbone": "efficientnet_b0",
            "num_classes": len(self.class_names),
            "class_names": self.class_names,
            "input_size": [3, self.image_size, self.image_size],
            "device": str(self.device),
            "parameters_total": 0,
            "parameters_trainable": 0,
        }


# Global singleton
engine = InferenceEngine()


def get_engine() -> InferenceEngine:
    return engine
