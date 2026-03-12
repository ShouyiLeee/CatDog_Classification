"""
PyTorch Dataset classes for CatDog classification.
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


CLASS_NAMES = ["cat", "dog"]
CLASS_TO_IDX: Dict[str, int] = {"cat": 0, "dog": 1}
IDX_TO_CLASS: Dict[int, str] = {0: "cat", 1: "dog"}


class CatDogDataset(Dataset):
    """
    Dataset for Cat/Dog binary classification.

    Expects directory structure:
        root/
          cat/image1.jpg ...
          dog/image1.jpg ...
    """

    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
        augment: bool = False,
    ):
        self.root = Path(root)
        self.transform = transform
        self.augment = augment
        self.samples: List[Tuple[Path, int]] = []
        self._load_samples()

    def _load_samples(self) -> None:
        for cls_name, cls_idx in CLASS_TO_IDX.items():
            cls_dir = self.root / cls_name
            if not cls_dir.exists():
                continue
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
                for img_path in sorted(cls_dir.glob(ext)):
                    self.samples.append((img_path, cls_idx))

        if not self.samples:
            raise RuntimeError(f"No images found in {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

    @property
    def class_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {"cat": 0, "dog": 0}
        for _, label in self.samples:
            counts[IDX_TO_CLASS[label]] += 1
        return counts


def get_transforms(split: str = "train", image_size: int = 224):
    """
    Get transforms for each split.

    Train: Random augmentation for regularization.
    Val/Test: Deterministic center-crop only.
    """
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    if split == "train":
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            transforms.RandomRotation(degrees=15),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(int(image_size * 1.15)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])


def build_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    image_size: int = 224,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> Dict[str, DataLoader]:
    """Build train/val/test DataLoaders."""
    data_dir = Path(data_dir)
    loaders = {}
    for split in ["train", "val", "test"]:
        split_dir = data_dir / split
        if not split_dir.exists():
            continue
        dataset = CatDogDataset(
            root=str(split_dir),
            transform=get_transforms(split, image_size),
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=(split == "train"),
        )
    return loaders
