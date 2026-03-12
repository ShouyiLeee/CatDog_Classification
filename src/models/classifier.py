"""
EfficientNet-B0 based Cat/Dog classifier with transfer learning.
"""
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights


NUM_CLASSES = 2
CLASS_NAMES = ["cat", "dog"]


class CatDogClassifier(nn.Module):
    """
    Binary Cat/Dog classifier based on EfficientNet-B0.

    Architecture:
        EfficientNet-B0 backbone (pretrained on ImageNet)
        └── Custom classifier head:
            ├── Dropout(0.3)
            ├── Linear(1280 -> 256)
            ├── SiLU activation
            ├── Dropout(0.2)
            └── Linear(256 -> 2)  # cat / dog logits

    The backbone is frozen during the first `freeze_epochs` epochs,
    then gradually unfrozen for fine-tuning.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
        pretrained: bool = True,
    ):
        super().__init__()
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)

        # Feature extractor (everything except the classifier)
        self.features = backbone.features
        self.avgpool = backbone.avgpool

        # Replace classifier head
        in_features = backbone.classifier[1].in_features  # 1280
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 256),
            nn.SiLU(),
            nn.Dropout(p=dropout * 0.7),
            nn.Linear(256, num_classes),
        )

        self.class_names = CLASS_NAMES

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def predict(self, x: torch.Tensor) -> Dict:
        """Run inference and return structured prediction dict."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=-1)
            conf, pred_idx = probs.max(dim=-1)
        return {
            "class_idx": pred_idx.cpu().tolist(),
            "class_name": [self.class_names[i] for i in pred_idx.cpu().tolist()],
            "confidence": conf.cpu().tolist(),
            "probabilities": probs.cpu().tolist(),
        }

    def freeze_backbone(self) -> None:
        """Freeze all backbone layers (for initial training)."""
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self, num_layers: int = -1) -> None:
        """
        Unfreeze backbone layers for fine-tuning.
        num_layers=-1 means unfreeze all.
        """
        feature_layers = list(self.features.children())
        if num_layers == -1:
            layers_to_unfreeze = feature_layers
        else:
            layers_to_unfreeze = feature_layers[-num_layers:]

        for layer in layers_to_unfreeze:
            for param in layer.parameters():
                param.requires_grad = True

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}


def build_model(
    checkpoint_path: Optional[str] = None,
    device: str = "cpu",
    **kwargs,
) -> CatDogClassifier:
    """Build model, optionally loading from checkpoint."""
    model = CatDogClassifier(**kwargs)

    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state_dict)

    model = model.to(device)
    return model
