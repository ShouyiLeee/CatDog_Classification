"""
TorchServe custom handler for CatDog EfficientNet-B0.

Handles: initialize -> preprocess -> inference -> postprocess
"""
import io
import json
import logging
import os
import time
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from ts.torch_handler.base_handler import BaseHandler

logger = logging.getLogger(__name__)

CLASS_NAMES = ["cat", "dog"]
IMAGE_SIZE = 224

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TRANSFORM = transforms.Compose([
    transforms.Resize(int(IMAGE_SIZE * 1.15)),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


class CatDogHandler(BaseHandler):
    """
    TorchServe handler for cat/dog binary classification.

    Model archive structure:
        catdog_classifier.mar
        ├── model.pt          (TorchScript)
        ├── handler.py        (this file)
        └── index_to_name.json
    """

    def __init__(self):
        super().__init__()
        self.initialized = False
        self.model_version = os.environ.get("MODEL_VERSION", "1.0.0")
        self.confidence_threshold = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.5"))

    def initialize(self, context) -> None:
        """Load TorchScript model from .mar archive."""
        self.manifest = context.manifest
        properties = context.system_properties

        model_dir = properties.get("model_dir")
        serialized_file = self.manifest["model"]["serializedFile"]
        model_pt_path = os.path.join(model_dir, serialized_file)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        logger.info(f"Loading model from {model_pt_path} on {self.device}")
        self.model = torch.jit.load(model_pt_path, map_location=self.device)
        self.model.eval()

        # Warm up
        dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=self.device)
        with torch.no_grad():
            _ = self.model(dummy)

        self.initialized = True
        logger.info("CatDogHandler initialized.")

    def preprocess(self, data: List[Dict]) -> torch.Tensor:
        """Convert raw bytes list to batched tensor."""
        tensors = []
        for item in data:
            raw = item.get("data") or item.get("body")
            if isinstance(raw, (bytes, bytearray)):
                image = Image.open(io.BytesIO(raw)).convert("RGB")
            else:
                raise ValueError("Expected image bytes")
            tensors.append(TRANSFORM(image))
        return torch.stack(tensors).to(self.device)

    @torch.no_grad()
    def inference(self, data: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.model(data)

    def postprocess(self, data: torch.Tensor) -> List[Dict]:
        """Convert logits to prediction dicts."""
        probs_batch = F.softmax(data, dim=-1).cpu().tolist()
        results = []
        for probs in probs_batch:
            pred_idx = int(torch.tensor(probs).argmax().item())
            confidence = float(probs[pred_idx])
            results.append({
                "prediction": CLASS_NAMES[pred_idx],
                "confidence": confidence,
                "probabilities": {cls: float(probs[i]) for i, cls in enumerate(CLASS_NAMES)},
                "model_version": self.model_version,
                "is_confident": confidence >= self.confidence_threshold,
            })
        return results
