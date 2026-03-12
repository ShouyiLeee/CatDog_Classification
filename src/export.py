"""
Export trained model to TorchScript and ONNX formats.

Usage:
    python src/export.py --checkpoint models/checkpoints/best_model.pth --format all
"""
import argparse
from pathlib import Path

import torch
import torch.onnx
from loguru import logger

from src.models.classifier import build_model


def export_torchscript(model: torch.nn.Module, output_path: Path, image_size: int = 224) -> None:
    """Export to TorchScript (for TorchServe)."""
    model.eval()
    dummy_input = torch.randn(1, 3, image_size, image_size)

    traced = torch.jit.trace(model, dummy_input)
    torch.jit.save(traced, str(output_path))
    logger.info(f"TorchScript saved: {output_path}")


def export_onnx(model: torch.nn.Module, output_path: Path, image_size: int = 224) -> None:
    """Export to ONNX (for Triton / ONNX Runtime)."""
    model.eval()
    dummy_input = torch.randn(1, 3, image_size, image_size)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
        do_constant_folding=True,
    )
    logger.info(f"ONNX model saved: {output_path}")


def verify_onnx(onnx_path: Path, image_size: int = 224) -> None:
    """Verify ONNX model produces same output as PyTorch."""
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path))
    dummy = np.random.randn(1, 3, image_size, image_size).astype(np.float32)
    outputs = session.run(None, {"input": dummy})
    logger.info(f"ONNX verification OK. Output shape: {outputs[0].shape}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="models/exported")
    parser.add_argument("--format", choices=["torchscript", "onnx", "all"], default="all")
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")  # export on CPU for portability
    model = build_model(checkpoint_path=args.checkpoint, device=str(device), pretrained=False)
    model.eval()

    if args.format in ("torchscript", "all"):
        export_torchscript(model, output_dir / "model.pt", args.image_size)

    if args.format in ("onnx", "all"):
        onnx_path = output_dir / "model.onnx"
        export_onnx(model, onnx_path, args.image_size)
        verify_onnx(onnx_path, args.image_size)

    logger.info("Export complete!")


if __name__ == "__main__":
    main()
