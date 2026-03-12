# ML Workflow Documentation

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    CatDog Classification Pipeline                │
└─────────────────────────────────────────────────────────────────┘

  Raw Data          Preprocessing         Training           Export
  ─────────         ────────────          ────────           ──────
  Oxford-IIIT  →   Resize + Crop   →   EfficientNet-B0  →  TorchScript
  Pet Dataset       Normalize            Transfer Learn      ONNX
  (~7,390 imgs)     Augment (train)
                                               │
                                               ▼
  Serving                              Evaluation
  ───────                              ──────────
  FastAPI      ←── TorchScript       Accuracy, F1
  TorchServe        model.pt         Precision, Recall
  Docker                             Confusion Matrix
  Prometheus
```

---

## Data Preprocessing Pipeline

### Dataset: Oxford-IIIT Pet Dataset

- **Total images**: ~7,390 (37 breeds: 12 cat, 25 dog)
- **Class mapping**: Uppercase first letter = cat, lowercase = dog
- **Split**: trainval (~5,912) + test (~3,669) per official annotations
- **Final split**: train (85% of trainval), val (15% of trainval), test (official)

### Class Distribution

```
Oxford-IIIT Pet:
  Cat breeds (12): Abyssinian, Bengal, Birman, Bombay, British_Shorthair,
                   Egyptian_Mau, Maine_Coon, Persian, Ragdoll, Russian_Blue,
                   Siamese, Sphynx
  Dog breeds (25): american_bulldog, american_pit_bull_terrier, basset_hound,
                   beagle, boxer, chihuahua, english_cocker_spaniel, ...

Binary labels:
  0 = cat
  1 = dog
```

### Image Transformations

#### Training Split (augmented)
```
Input Image (variable size)
    │
    ├── RandomResizedCrop(224, scale=(0.7, 1.0))   # crops 70-100% of image
    ├── RandomHorizontalFlip(p=0.5)                 # 50% flip probability
    ├── ColorJitter(brightness=0.3,                 # random color variation
    │              contrast=0.3,
    │              saturation=0.2,
    │              hue=0.05)
    ├── RandomRotation(degrees=15)                  # +/- 15 degree rotation
    ├── RandomGrayscale(p=0.05)                     # 5% chance grayscale
    ├── ToTensor()                                  # [0, 255] -> [0.0, 1.0]
    └── Normalize(mean=[0.485, 0.456, 0.406],       # ImageNet normalization
                  std=[0.229, 0.224, 0.225])
    │
    Output: torch.Tensor [3, 224, 224], float32
```

#### Validation/Test Split (deterministic)
```
Input Image (variable size)
    │
    ├── Resize(258)        # 224 * 1.15 = 257.6 ≈ 258
    ├── CenterCrop(224)    # deterministic center crop
    ├── ToTensor()
    └── Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    │
    Output: torch.Tensor [3, 224, 224], float32
```

#### Why ImageNet normalization?
EfficientNet-B0 was pretrained on ImageNet. Using the same normalization
statistics (mean/std per channel) ensures the input distribution matches
what the backbone was trained on, improving transfer learning.

---

## Training Pipeline

### Model Architecture

```
EfficientNet-B0 (pretrained on ImageNet-1K)
├── features (8 MBConv blocks)
│   ├── Stem conv: 3 -> 32 channels (3x3, stride 2)
│   ├── MBConv1: 32 -> 16, k=3, no expansion
│   ├── MBConv6: 16 -> 24, k=3, expansion=6 (x2 layers)
│   ├── MBConv6: 24 -> 40, k=5, expansion=6 (x2 layers)
│   ├── MBConv6: 40 -> 80, k=3, expansion=6 (x3 layers)
│   ├── MBConv6: 80 -> 112, k=5, expansion=6 (x3 layers)
│   ├── MBConv6: 112 -> 192, k=5, expansion=6 (x4 layers)
│   └── MBConv6: 192 -> 320, k=3, expansion=6 (x1 layer)
├── avgpool (AdaptiveAvgPool2d -> [1280])
└── classifier (custom head)
    ├── Dropout(0.3)
    ├── Linear(1280 -> 256)
    ├── SiLU()
    ├── Dropout(0.21)
    └── Linear(256 -> 2)       # cat=0, dog=1
```

**Parameter counts** (approximate):
- Total parameters: ~5.3M
- Frozen (during warm-up): ~5.0M
- Trainable (during warm-up): ~0.3M (head only)
- Trainable (after unfreeze): ~5.3M

### Freeze / Unfreeze Strategy

```
Epochs 1-5 (Warm-up Phase):
  ┌─────────────────────────────┐
  │  Backbone (FROZEN)          │  No gradient updates
  │  ┌─────────────────────┐    │  Prevents destroying
  │  │  features (frozen)  │    │  pretrained features
  │  └─────────────────────┘    │
  │  Classifier head (trainable)│  Only head trains
  └─────────────────────────────┘
  Optimizer: AdamW(lr=1e-3, wd=1e-4)
  Scheduler: LinearLR warmup (start_factor=0.1, 5 steps)

Epoch 6+ (Fine-tuning Phase):
  ┌─────────────────────────────┐
  │  Backbone last 3 blocks     │  Gradually unfrozen
  │  ┌─────────────────────┐    │  Allows domain adaptation
  │  │  features[-3:] (on) │    │
  │  └─────────────────────┘    │
  │  Classifier head (trainable)│
  └─────────────────────────────┘
  Optimizer: AdamW(lr=1e-4, wd=1e-4)   # 10x lower LR
  Scheduler: CosineAnnealingLR(T_max=15, eta_min=1e-6)
```

### Optimizer Configuration

| Phase | Optimizer | LR | Weight Decay | Gradient Clip |
|-------|-----------|-----|--------------|---------------|
| Warm-up | AdamW | 1e-3 | 1e-4 | 1.0 |
| Fine-tune | AdamW | 1e-4 | 1e-4 | 1.0 |

**Loss function**: CrossEntropyLoss with `label_smoothing=0.1`
- Label smoothing prevents overconfidence and improves calibration

### Learning Rate Schedule

```
LR
^
|  /‾‾‾\
|/      ‾‾‾----______
|                    ‾‾‾‾‾‾‾---___
└────────────────────────────────→ Epoch
 0   5   10   15   20

Phase 1 (epochs 1-5):  Linear warmup from 1e-4 to 1e-3
Phase 2 (epochs 6-20): Cosine anneal from 1e-4 to 1e-6
```

### Mixed Precision Training (CUDA only)

When a GPU is available, training uses PyTorch AMP (Automatic Mixed Precision):
```python
# Forward pass in float16
with torch.autocast(device_type="cuda"):
    logits = model(images)
    loss = criterion(logits, labels)

# Backward pass with loss scaling
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
scaler.step(optimizer)
scaler.update()
```

This typically provides **1.5-2x speedup** on NVIDIA GPUs with minimal accuracy loss.

---

## Evaluation Metrics

All metrics are computed on held-out validation and test sets.

### Primary Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| Accuracy | (TP+TN) / N | Overall correct predictions |
| F1 Score | 2*(P*R)/(P+R) | Harmonic mean of precision & recall |
| Precision | TP / (TP+FP) | Of predicted dogs, % actually dogs |
| Recall | TP / (TP+FN) | Of actual dogs, % correctly identified |
| AUC-ROC | Area under ROC | Discrimination ability across thresholds |

**Positive class**: dog (label=1)

### Confusion Matrix

```
              Predicted
              Cat    Dog
Actual  Cat  [TN]   [FP]
        Dog  [FN]   [TP]

Expected results (EfficientNet-B0 on Oxford-IIIT):
  Accuracy: ~93-96%
  F1: ~93-96%
  AUC: ~0.97-0.99
```

### Early Stopping

The best checkpoint is saved whenever `val_accuracy` improves. Training
does not use explicit early stopping — the best model is always preserved.

---

## Model Export Pipeline

### 1. TorchScript Export (for TorchServe)

```python
model.eval()
dummy = torch.randn(1, 3, 224, 224)
traced = torch.jit.trace(model, dummy)
torch.jit.save(traced, "models/exported/model.pt")
```

**Why trace vs script?**
- `torch.jit.trace` is used because EfficientNet has no Python control flow
  that varies with input shape
- The traced model is ~21MB and runs without Python interpreter

### 2. ONNX Export (for ONNX Runtime / Triton)

```python
torch.onnx.export(
    model,
    dummy_input,
    "models/exported/model.onnx",
    opset_version=17,          # latest stable opset
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={             # variable batch size
        "input": {0: "batch_size"},
        "output": {0: "batch_size"},
    },
    do_constant_folding=True,  # fuse constant operations
)
```

**ONNX benefits**:
- Runs on ONNX Runtime (faster CPU inference than PyTorch)
- Compatible with Triton Inference Server
- Hardware-agnostic (CPU, CUDA, TensorRT, CoreML, etc.)

### 3. TorchServe Packaging

```
models/exported/model.pt
serving/torchserve/handler.py
serving/torchserve/index_to_name.json
    │
    └──> torch-model-archiver
    │
    └──> serving/torchserve/model_store/catdog_classifier.mar
```

The `.mar` archive contains all files needed for TorchServe to serve the model,
including the TorchScript file and the custom Python handler.

---

## Full Pipeline Summary

```
1. Download data
   python src/data/download.py
   Output: data/raw/oxford-iiit-pet/

2. Organize dataset
   python src/data/download.py --skip-download
   Output: data/processed/{train,val,test}/{cat,dog}/

3. Train model
   python src/train.py --epochs 20 --batch-size 32
   Output: models/checkpoints/best_model.pth
           models/checkpoints/history.json
           models/checkpoints/test_results.json

4. Export model
   python src/export.py --checkpoint models/checkpoints/best_model.pth
   Output: models/exported/model.pt      (TorchScript)
           models/exported/model.onnx    (ONNX)

5. Package for TorchServe
   python scripts/package_torchserve.py --model-path models/exported/model.pt
   Output: serving/torchserve/model_store/catdog_classifier.mar

6. Serve
   uvicorn serving.fastapi.app.main:app --port 8000
   or
   docker-compose up -d
```
