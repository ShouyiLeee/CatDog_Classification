"""
Download and prepare datasets for CatDog classification.
Supports Oxford-IIIT Pet Dataset (via torchvision) and manual Kaggle setup.
"""
import os
import shutil
import logging
from pathlib import Path
from typing import Tuple

import torchvision
from torchvision.datasets import OxfordIIITPet
from sklearn.model_selection import train_test_split
from PIL import Image
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Only keep cat and dog species
CAT_BREEDS = {
    "Abyssinian", "Bengal", "Birman", "Bombay", "British_Shorthair",
    "Egyptian_Mau", "Maine_Coon", "Persian", "Ragdoll", "Russian_Blue",
    "Siamese", "Sphynx"
}

DOG_BREEDS = {
    "american_bulldog", "american_pit_bull_terrier", "basset_hound", "beagle",
    "boxer", "chihuahua", "english_cocker_spaniel", "english_setter",
    "german_shorthaired", "great_pyrenees", "havanese", "japanese_chin",
    "keeshond", "leonberger", "miniature_pinscher", "newfoundland",
    "pomeranian", "pug", "saint_bernard", "samoyed", "scottish_terrier",
    "shiba_inu", "staffordshire_bull_terrier", "wheaten_terrier",
    "yorkshire_terrier"
}

CLASS_NAMES = ["cat", "dog"]


def download_oxford_pet(raw_dir: Path) -> None:
    """Download Oxford-IIIT Pet dataset using torchvision."""
    logger.info("Downloading Oxford-IIIT Pet dataset...")
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Download both splits
    for split in ["trainval", "test"]:
        OxfordIIITPet(
            root=str(raw_dir),
            split=split,
            download=True
        )
    logger.info(f"Dataset downloaded to {raw_dir}")


def get_class_label(breed_name: str) -> int:
    """Map breed name to binary class (0=cat, 1=dog)."""
    # Oxford-IIIT: cats start with uppercase, dogs with lowercase
    if breed_name[0].isupper():
        return 0  # cat
    else:
        return 1  # dog


def organize_dataset(raw_dir: Path, processed_dir: Path, val_split: float = 0.15) -> None:
    """
    Organize raw Oxford-IIIT Pet data into train/val/test splits.

    Structure:
        processed/
          train/cat/  train/dog/
          val/cat/    val/dog/
          test/cat/   test/dog/
    """
    logger.info("Organizing dataset...")

    # Create directory structure
    for split in ["train", "val", "test"]:
        for cls in CLASS_NAMES:
            (processed_dir / split / cls).mkdir(parents=True, exist_ok=True)

    images_dir = raw_dir / "oxford-iiit-pet" / "images"
    if not images_dir.exists():
        raise FileNotFoundError(f"Images not found at {images_dir}. Run download first.")

    # Collect all images with labels
    all_images = []
    for img_path in sorted(images_dir.glob("*.jpg")):
        breed = "_".join(img_path.stem.split("_")[:-1])  # remove trailing number
        label = get_class_label(breed)
        all_images.append((img_path, label))

    logger.info(f"Total images: {len(all_images)}")

    # Load test annotations
    test_annotation = raw_dir / "oxford-iiit-pet" / "annotations" / "test.txt"
    test_names = set()
    if test_annotation.exists():
        with open(test_annotation) as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    test_names.add(parts[0])

    test_images = [(p, l) for p, l in all_images if p.stem in test_names]
    trainval_images = [(p, l) for p, l in all_images if p.stem not in test_names]

    # Split trainval -> train + val
    labels = [l for _, l in trainval_images]
    train_imgs, val_imgs, _, _ = train_test_split(
        trainval_images, labels,
        test_size=val_split,
        random_state=42,
        stratify=labels
    )

    splits = {"train": train_imgs, "val": val_imgs, "test": test_images}

    for split_name, split_data in splits.items():
        cats = sum(1 for _, l in split_data if l == 0)
        dogs = sum(1 for _, l in split_data if l == 1)
        logger.info(f"{split_name}: {len(split_data)} images (cats={cats}, dogs={dogs})")

        for img_path, label in tqdm(split_data, desc=f"Copying {split_name}"):
            cls_name = CLASS_NAMES[label]
            dest = processed_dir / split_name / cls_name / img_path.name
            if not dest.exists():
                shutil.copy2(img_path, dest)

    logger.info(f"Dataset organized at {processed_dir}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Download and prepare CatDog dataset")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    if not args.skip_download:
        download_oxford_pet(args.raw_dir)

    organize_dataset(args.raw_dir, args.processed_dir, args.val_split)
    logger.info("Dataset preparation complete!")


if __name__ == "__main__":
    main()
