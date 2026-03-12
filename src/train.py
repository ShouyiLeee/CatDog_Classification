"""
Training script for CatDog EfficientNet-B0 classifier.

Usage:
    python src/train.py --data-dir data/processed --epochs 20 --batch-size 32
"""
import argparse
import json
import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm
from loguru import logger

from src.data.dataset import build_dataloaders
from src.models.classifier import CatDogClassifier, build_model
from src.utils.metrics import compute_metrics


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
) -> Dict[str, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    pbar = tqdm(loader, desc="Train", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.autocast(device_type=device.type):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct/total:.4f}")

    return {"loss": total_loss / total, "accuracy": correct / total}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for images, labels in tqdm(loader, desc="Eval", leave=False):
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    metrics = compute_metrics(all_labels, all_preds)
    metrics["loss"] = total_loss / total
    metrics["accuracy"] = correct / total
    return metrics


def train(args: argparse.Namespace) -> None:
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on {device}")

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Data
    loaders = build_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    logger.info(f"Train: {len(loaders['train'].dataset)} | Val: {len(loaders['val'].dataset)} samples")

    # Model
    model = build_model(
        checkpoint_path=args.resume_from if args.resume else None,
        device=str(device),
        pretrained=True,
    )
    params = model.count_parameters()
    logger.info(f"Parameters: {params['total']:,} total, {params['trainable']:,} trainable")

    # Freeze backbone for warm-up phase
    if args.freeze_epochs > 0:
        model.freeze_backbone()
        logger.info(f"Backbone frozen for {args.freeze_epochs} warm-up epochs")

    # Optimizer and scheduler
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    warmup_steps = args.freeze_epochs if args.freeze_epochs > 0 else 3
    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=0.1, total_iters=warmup_steps),
            CosineAnnealingLR(optimizer, T_max=args.epochs - warmup_steps, eta_min=1e-6),
        ],
        milestones=[warmup_steps],
    )

    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    best_val_acc = 0.0
    history: Dict = {"train": [], "val": []}

    for epoch in range(1, args.epochs + 1):
        # Unfreeze backbone after warm-up
        if epoch == args.freeze_epochs + 1:
            model.unfreeze_backbone(num_layers=3)
            logger.info(f"Epoch {epoch}: Unfreezing last 3 backbone layers")
            # Re-create optimizer with all parameters
            optimizer = optim.AdamW(
                model.parameters(),
                lr=args.lr * 0.1,
                weight_decay=args.weight_decay,
            )

        t0 = time.time()
        train_metrics = train_one_epoch(model, loaders["train"], optimizer, criterion, device, scaler)
        val_metrics = evaluate(model, loaders["val"], criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        logger.info(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"Train loss={train_metrics['loss']:.4f} acc={train_metrics['accuracy']:.4f} | "
            f"Val loss={val_metrics['loss']:.4f} acc={val_metrics['accuracy']:.4f} | "
            f"F1={val_metrics.get('f1', 0):.4f} | "
            f"LR={optimizer.param_groups[0]['lr']:.2e} | "
            f"{elapsed:.1f}s"
        )

        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

        # Save best model
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": best_val_acc,
                    "val_metrics": val_metrics,
                    "args": vars(args),
                },
                checkpoint_dir / "best_model.pth",
            )
            logger.info(f"  Saved best model (val_acc={best_val_acc:.4f})")

        # Save epoch checkpoint
        if epoch % args.save_every == 0:
            torch.save(
                {"epoch": epoch, "model_state_dict": model.state_dict()},
                checkpoint_dir / f"epoch_{epoch:03d}.pth",
            )

    # Save training history
    with open(checkpoint_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    logger.info(f"Training complete. Best val accuracy: {best_val_acc:.4f}")

    # Final test evaluation
    if "test" in loaders:
        best_model = build_model(
            checkpoint_path=str(checkpoint_dir / "best_model.pth"),
            device=str(device),
            pretrained=False,
        )
        test_metrics = evaluate(best_model, loaders["test"], criterion, device)
        logger.info(f"Test accuracy: {test_metrics['accuracy']:.4f} | F1: {test_metrics.get('f1', 0):.4f}")
        with open(checkpoint_dir / "test_results.json", "w") as f:
            json.dump(test_metrics, f, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CatDog EfficientNet-B0")
    parser.add_argument("--data-dir", type=str, default="data/processed", help="Path to processed dataset")
    parser.add_argument("--checkpoint-dir", type=str, default="models/checkpoints", help="Checkpoint save dir")
    parser.add_argument("--backbone", type=str, default="efficientnet_b0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--freeze-epochs", type=int, default=5, help="Epochs to freeze backbone")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-from", type=str, default="models/checkpoints/best_model.pth")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
