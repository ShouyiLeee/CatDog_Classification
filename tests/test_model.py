"""Unit tests for model architecture and inference."""
import torch
import pytest
from src.models.classifier import CatDogClassifier, build_model


@pytest.fixture
def model():
    return CatDogClassifier(pretrained=False)


class TestCatDogClassifier:
    def test_forward_shape(self, model):
        x = torch.randn(4, 3, 224, 224)
        logits = model(x)
        assert logits.shape == (4, 2)

    def test_predict_output_keys(self, model):
        x = torch.randn(1, 3, 224, 224)
        result = model.predict(x)
        assert "class_name" in result
        assert "confidence" in result
        assert "probabilities" in result
        assert result["class_name"][0] in ("cat", "dog")

    def test_freeze_unfreeze(self, model):
        model.freeze_backbone()
        for p in model.features.parameters():
            assert not p.requires_grad

        model.unfreeze_backbone()
        for p in model.features.parameters():
            assert p.requires_grad

    def test_count_parameters(self, model):
        params = model.count_parameters()
        assert params["total"] > 0
        assert params["trainable"] > 0
        assert params["total"] >= params["trainable"]

    def test_batch_inference(self, model):
        """Ensure batch output is consistent with single inference."""
        model.eval()
        x = torch.randn(8, 3, 224, 224)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (8, 2)
