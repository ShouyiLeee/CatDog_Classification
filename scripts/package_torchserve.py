"""
Package model + handler into a TorchServe .mar archive.

Usage:
    python scripts/package_torchserve.py \\
        --model-path models/exported/model.pt \\
        --handler serving/torchserve/handler.py \\
        --output-dir serving/torchserve/model_store
"""
import argparse
import json
import subprocess
from pathlib import Path


def package(model_path: str, handler_path: str, output_dir: str, version: str = "1.0") -> None:
    output_dir_p = Path(output_dir)
    output_dir_p.mkdir(parents=True, exist_ok=True)

    # Create index_to_name.json
    index_map = {"0": "cat", "1": "dog"}
    index_file = Path("serving/torchserve/index_to_name.json")
    index_file.parent.mkdir(parents=True, exist_ok=True)
    index_file.write_text(json.dumps(index_map, indent=2))

    cmd = [
        "torch-model-archiver",
        "--model-name", "catdog_classifier",
        "--version", version,
        "--serialized-file", model_path,
        "--handler", handler_path,
        "--extra-files", str(index_file),
        "--export-path", output_dir,
        "--force",
    ]

    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ERROR: {result.stderr}")
        raise RuntimeError("torch-model-archiver failed")
    print(f"Model archive created: {output_dir}/catdog_classifier.mar")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--handler", required=True)
    parser.add_argument("--output-dir", default="serving/torchserve/model_store")
    parser.add_argument("--version", default="1.0")
    args = parser.parse_args()
    package(args.model_path, args.handler, args.output_dir, args.version)
