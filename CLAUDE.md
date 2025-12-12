# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This is a professional banana disease classification system using Deep Learning with PyTorch. The system classifies banana leaf diseases into 4 categories: Cordana, Healthy, Pestalotiopsis, and Sigatoka (with Fusarium T4 planned). Uses Python 3.13 with PyTorch 2.0+, timm for SOTA architectures, and Albumentations for data augmentation.

## Development Commands

### Environment Setup
```bash
# IMPORTANT: Always activate virtual environment first
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Verify installation and check GPU availability
python check_system.py
```

### Training
```bash
# ALWAYS activate venv first before running any scripts
source venv/bin/activate

# Quick test run (2 epochs, no wandb) - recommended for testing changes
python scripts/train.py --data_dir ./data/train --quick_test

# Basic training with default config (convnext_base, 50 epochs)
python scripts/train.py --data_dir ./data/train --model convnext_base --epochs 50 --batch_size 32

# Training with custom augmentation level (light|medium|heavy)
# - light: >3000 images per dataset
# - medium: 1000-3000 images (DEFAULT, recommended)
# - heavy: <1000 images per dataset
python scripts/train.py --data_dir ./data/train --augmentation heavy --lr 1e-4

# Training with separate validation directory
python scripts/train.py --data_dir ./data/train --val_dir ./data/val --epochs 50

# Resume from YAML config file
python scripts/train.py --config path/to/config.yaml

# Disable wandb logging (useful for local testing)
python scripts/train.py --data_dir ./data/train --no_wandb

# CPU-only training (if no GPU available)
python scripts/train.py --data_dir ./data/train --device cpu --batch_size 16
```

### Evaluation
```bash
# Basic evaluation on test set
python scripts/evaluate.py --checkpoint checkpoints/best_model.pth --data_dir ./data/test

# Evaluation with Test-Time Augmentation (TTA) - improves accuracy by ~1-2%
python scripts/evaluate.py --checkpoint checkpoints/best_model.pth --data_dir ./data/test --use_tta

# Save results to custom directory
python scripts/evaluate.py --checkpoint checkpoints/best_model.pth --data_dir ./data/test --output_dir ./my_results
```

### Interpretability
```bash
# Generate interpretability visualizations for single image
python scripts/interpret.py --model_path checkpoints/best_model.pth --image_path test_image.jpg
```

### Testing
```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_models.py -v

# Run with coverage report
pytest --cov=. tests/

# Run only fast tests (skip slow ones)
pytest tests/ -m "not slow"
```

### Dataset Verification
```bash
# Verify dataset structure and print statistics
python verify_dataset.py --data_dir ./data/train
```

## Architecture

### Configuration System

The project uses a **dataclass-based configuration system** ([config/config.py](config/config.py:1)) with strict type checking and validation. This is the central control point for all experiments.

**Key Configuration Classes:**
- **DataConfig** ([config/config.py:13-52](config/config.py#L13-L52)): Dataset paths, classes, image size, augmentation levels, DataLoader settings
- **ModelConfig** ([config/config.py:56-76](config/config.py#L56-L76)): Model architecture, pretrained weights, dropout rates, custom classification head
- **TrainingConfig** ([config/config.py:80-130](config/config.py#L80-L130)): All training hyperparameters (optimizer, scheduler, loss function, mixed precision, gradient accumulation, early stopping)
- **LoggingConfig** ([config/config.py:134-156](config/config.py#L134-L156)): Wandb and TensorBoard configuration, checkpoint directories
- **InterpretabilityConfig** ([config/config.py:160-179](config/config.py#L160-L179)): Methods for model interpretation (GradCAM, Integrated Gradients, etc.)

**CRITICAL - Class Label Order:** The class order in `DataConfig.classes` ([config/config.py:25-30](config/config.py#L25-L30)) determines label indices:
```python
classes: List[str] = field(default_factory=lambda: [
    "cordana",        # Clase 0
    "healthy",        # Clase 1
    "pestalotiopsis", # Clase 2
    "sigatoka"        # Clase 3
])
```
**DO NOT modify this order** unless creating a new model from scratch, as it will break compatibility with existing checkpoints. The indices must match exactly between training and inference.

**Predefined Configs:**
- `get_quick_test_config()` ([config/config.py:247-254](config/config.py#L247-L254)): Fast testing (2 epochs, no wandb, 8 batch size)
- `get_production_config()` ([config/config.py:257-265](config/config.py#L257-L265)): Optimized for full training (100 epochs, 64 batch size, AMP enabled)
- `get_interpretability_config()` ([config/config.py:268-279](config/config.py#L268-L279)): Focus on model interpretability with ViT architecture

**How to use configs:**
```python
# Method 1: Use predefined config
from config.config import get_quick_test_config
config = get_quick_test_config()

# Method 2: Create custom config
from config.config import Config
config = Config()
config.model.name = "convnext_large"
config.training.learning_rate = 5e-5

# Method 3: Load from YAML file
config = Config.load("my_config.yaml")

# Method 4: Save current config
config.save("experiment_config.yaml")
```

### Data Pipeline

**Dataset** ([data/dataset.py](data/dataset.py)):
- `BananaDiseaseDataset`: Main dataset class with automatic class detection, optional image caching, and class weight computation
- **Required directory structure:** `data_dir/class_name/*.jpg` (e.g., `data/train/cordana/img001.jpg`)
- Supports stratified train/val/test splits via `create_data_splits()`
- Automatically computes class weights for handling imbalanced datasets (applied in loss function)
- Key methods:
  - `print_statistics()`: Shows dataset distribution
  - `get_class_weights_tensor()`: Returns PyTorch tensor of class weights

**Augmentation** ([data/augmentation.py](data/augmentation.py)):
- Uses **Albumentations** for professional-grade augmentation with on-the-fly transforms (no pre-generated images)
- **Three augmentation levels:**
  - `light` ([data/augmentation.py:21-54](data/augmentation.py#L21-L54)): For large datasets (>3000 images) - minimal augmentation
  - `medium` ([data/augmentation.py:57-149](data/augmentation.py#L57-L149)): **DEFAULT** - for medium datasets (1k-3k images) - includes flips, rotations, color jitter, blur, noise, shadows, dropout
  - `heavy` ([data/augmentation.py:152-266](data/augmentation.py#L152-L266)): For small datasets (<1000 images) - aggressive augmentation including perspective, rain effects, compression
- Validation/Test transforms ([data/augmentation.py:269-296](data/augmentation.py#L269-L296)): Only resize, center crop, and normalize (no augmentation)
- All transforms use ImageNet normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
- Returns PyTorch tensors in CHW format via `ToTensorV2()`
- **Test-Time Augmentation (TTA)** available via `get_test_time_augmentation()` for inference

### Model Architecture

**BananaClassifier** ([models/classifier.py](models/classifier.py)):
- Wrapper around **timm** (PyTorch Image Models) for access to 800+ SOTA architectures
- Supports any timm model via the `model_name` parameter
- Custom classification head with fully-connected layers, BatchNorm, GELU, and Dropout
- Features:
  - `freeze_backbone()` / `unfreeze_backbone()`: For transfer learning control
  - `unfreeze_last_n_layers(n)`: Gradual unfreezing strategy
  - `get_features()`: Extract features for visualization/analysis

**ModelRegistry** ([models/classifier.py](models/classifier.py)):
- Curated list of recommended models organized by category
- `get_recommended_model(dataset_size)`: Returns optimal model based on dataset size
- Categories: ConvNeXt (recommended), EfficientNet, ViT, Swin, ResNet

Recommended models:
- **Small datasets (<1k)**: `convnext_tiny`
- **Medium datasets (1k-5k)**: `convnext_base` (default)
- **Large datasets (>5k)**: `convnext_large`

### Training System

**Trainer** ([training/trainer.py](training/trainer.py:29)):
Professional training loop with modern PyTorch optimizations implemented in the `Trainer` class.

**Key Features:**
- **Mixed Precision Training (AMP)** ([training/trainer.py:75-76](training/trainer.py#L75-L76)): Uses `torch.cuda.amp.autocast` and `GradScaler` for ~2x speedup on GPU
- **Gradient Accumulation** ([training/trainer.py:79](training/trainer.py#L79)): Simulates larger batch sizes when GPU memory is limited
- **Gradient Clipping** ([training/trainer.py:82](training/trainer.py#L82)): Prevents exploding gradients (max_grad_norm=1.0)
- **Early Stopping** ([training/trainer.py:85-88](training/trainer.py#L85-L88)): Stops training when validation doesn't improve (default patience=10)
- **Learning Rate Scheduling** ([training/trainer.py:297-301](training/trainer.py#L297-L301)): Supports Cosine, ReduceLROnPlateau, OneCycle
- **Wandb Integration** ([training/trainer.py:101-114](training/trainer.py#L101-L114)): Automatic experiment tracking and model watching
- **Checkpointing** ([training/trainer.py:376-403](training/trainer.py#L376-L403)): Saves best model automatically

**Key Methods:**
- `train()` ([training/trainer.py:269](training/trainer.py#L269)): Main training loop
- `train_epoch()` ([training/trainer.py:116](training/trainer.py#L116)): Single epoch with tqdm progress bar and batch-level logging
- `validate_epoch()` ([training/trainer.py:204](training/trainer.py#L204)): Validation with per-class metrics
- `save_checkpoint()` ([training/trainer.py:376](training/trainer.py#L376)) / `load_checkpoint()` ([training/trainer.py:405](training/trainer.py#L405)): Model persistence
- `save_history()` ([training/trainer.py:427](training/trainer.py#L427)): Exports training history to JSON

**Wandb Logging** (if enabled):
- Train/val loss and accuracy per epoch
- Per-class validation accuracy for each class
- Learning rate tracking
- Model gradients and weights (via `wandb.watch()`)
- Batch-level metrics every N batches (configurable via `log_interval`)

**Checkpoint Contents** ([training/trainer.py:384-392](training/trainer.py#L384-L392)):
```python
{
    'epoch': current_epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'scheduler_state_dict': scheduler.state_dict(),  # if using scheduler
    'best_val_acc': best_val_acc,
    'best_val_loss': best_val_loss,
    'history': training_history,
    'config': full_config_dict
}
```

**Resuming Training:**
```python
from training.trainer import Trainer

trainer = Trainer(...)
trainer.load_checkpoint('checkpoints/checkpoint_epoch_30.pth')
trainer.train(epochs=50)  # Continues from epoch 30
```

### Experiment Tracking

**Wandb Integration** (can be disabled with `--no_wandb` flag):
- Initializes automatically on first training run ([training/trainer.py:105-114](training/trainer.py#L105-L114))
- Login required: `wandb login` (first time only)
- Logs all config parameters from dataclass config
- Real-time metrics during training (every `log_interval` batches)
- Model gradient and weight visualization via `wandb.watch()`
- Creates dashboard with loss curves, accuracy plots, and per-class metrics

**First-time Wandb setup:**
```bash
# Login to wandb (one-time setup)
wandb login

# Or use offline mode
export WANDB_MODE=offline

# Or disable completely
python scripts/train.py --data_dir ./data/train --no_wandb
```

### Expected Directory Structure

**Input Data Structure:**
```
data/
  train/              # Training set
    cordana/          # Class 0 directory
      img001.jpg
      img002.jpg
    healthy/          # Class 1 directory
    pestalotiopsis/   # Class 2 directory
    sigatoka/         # Class 3 directory
  val/                # Validation set (optional, can use same as train with split)
    cordana/
    healthy/
    pestalotiopsis/
    sigatoka/
  test/               # Test set
    cordana/
    healthy/
    pestalotiopsis/
    sigatoka/
```

**Output Directories (auto-created):**
- `checkpoints/`: Model checkpoints (.pth files)
- `outputs/`: Training outputs and experiment results
- `logs/`: TensorBoard logs
- `interpretations/`: Interpretability visualizations (GradCAM, etc.)

**File formats:** Supports JPG, PNG, JPEG. Images are automatically resized to 224x224 (or custom size from config).

## Technical Notes

### Training Script Flow
Understanding the training workflow in [scripts/train.py](scripts/train.py:151):
1. **Argument parsing** ([scripts/train.py:152-201](scripts/train.py#L152-L201)): CLI args override config defaults
2. **Config creation** ([scripts/train.py:203-209](scripts/train.py#L203-L209)): Loads from YAML or uses defaults
3. **Seed fixing** ([scripts/train.py:31-43](scripts/train.py#L31-L43)): Sets all random seeds for reproducibility
4. **Dataset creation** ([scripts/train.py:256-279](scripts/train.py#L256-L279)): Loads data with appropriate transforms
5. **Model instantiation** ([scripts/train.py:294-303](scripts/train.py#L294-L303)): Creates BananaClassifier with config params
6. **Optimizer/Scheduler creation** ([scripts/train.py:46-122](scripts/train.py#L46-L122)): Factory functions for optimizer and scheduler
7. **Class weight computation** ([scripts/train.py:318-321](scripts/train.py#L318-L321)): For imbalanced datasets
8. **Trainer initialization** ([scripts/train.py:326-335](scripts/train.py#L326-L335)): Assembles all components
9. **Training loop** ([scripts/train.py:338](scripts/train.py#L338)): Calls `trainer.train()`
10. **Config saving** ([scripts/train.py:341](scripts/train.py#L341)): Saves final config to YAML

### Loss Functions
Available via `TrainingConfig.loss_fn` ([config/config.py:100](config/config.py#L100)):
- `cross_entropy`: Standard cross-entropy loss (default)
- `label_smoothing`: Cross-entropy with label smoothing (reduces overconfidence, smoothing=0.1)
- `focal_loss`: For extremely imbalanced datasets (not yet implemented)
- **Class weights** are automatically computed from dataset distribution and applied to loss ([scripts/train.py:318-323](scripts/train.py#L318-L323))

### Optimizers
Available via `TrainingConfig.optimizer` ([config/config.py:89](config/config.py#L89)):
- `adamw`: AdamW with decoupled weight decay (recommended, default)
- `sgd`: SGD with momentum (momentum=0.9)
- `adam`: Standard Adam

Configuration in [scripts/train.py:46-81](scripts/train.py#L46-L81).

### Learning Rate Schedulers
Available via `TrainingConfig.scheduler` ([config/config.py:95](config/config.py#L95)):
- `cosine`: Cosine annealing with warmup (smooth decay to min_lr)
- `plateau`: ReduceLROnPlateau (reduces on validation loss plateau, patience=5)
- `onecycle`: OneCycle policy (fast convergence, requires steps_per_epoch)

Configuration in [scripts/train.py:84-122](scripts/train.py#L84-L122).

### Mixed Precision Training (AMP)
- Enabled by default: `TrainingConfig.use_amp = True` ([config/config.py:110](config/config.py#L110))
- Implementation: [training/trainer.py:140-163](training/trainer.py#L140-L163)
- Uses `torch.cuda.amp.autocast` and `GradScaler` for automatic mixed precision
- Provides ~2x speedup on modern GPUs with minimal accuracy impact (<0.1%)
- Can disable with: `config.training.use_amp = False`

### Gradient Accumulation
- Simulates larger batch sizes when GPU memory is limited
- Set via `TrainingConfig.gradient_accumulation_steps` ([config/config.py:86](config/config.py#L86))
- Example: `batch_size=16, gradient_accumulation_steps=2` → effective batch_size=32
- Implementation: [training/trainer.py:144-172](training/trainer.py#L144-L172)

### Multi-GPU Training
The codebase is **single-GPU by default**. For multi-GPU training:
1. Wrap model with `torch.nn.DataParallel` or `DistributedDataParallel`
2. Scale batch size linearly with number of GPUs
3. Scale learning rate by sqrt(num_gpus) or linear scaling rule
4. Modify Trainer class to handle distributed training
5. Use `torch.distributed.launch` or `torchrun`

**Not currently implemented** - would require significant changes to Trainer class.

### Interpretability Methods
The system supports multiple interpretation methods via [interpretation/](interpretation/) modules:
- **Integrated Gradients** ([interpretation/grad_methods.py](interpretation/grad_methods.py)): Attribution method showing feature importance
- **GradCAM** ([interpretation/grad_methods.py](interpretation/grad_methods.py)): Gradient-weighted Class Activation Mapping (heatmaps)
- **Attention Maps** ([interpretation/attention_maps.py](interpretation/attention_maps.py)): For transformer models (ViT, Swin)
- **Occlusion** ([interpretation/grad_methods.py](interpretation/grad_methods.py)): Systematic occlusion analysis
- **Feature Visualization** ([interpretation/feature_viz.py](interpretation/feature_viz.py)): Feature map analysis

### Common Pitfalls and Important Notes

**1. Class Order Modification:**
- **NEVER** change the order of classes in `DataConfig.classes` after training starts
- Changing order breaks checkpoint compatibility (class 0 will map to wrong disease)
- If you must add/remove classes, train a new model from scratch

**2. Checkpoint Compatibility:**
- Checkpoints store the model architecture implicitly via state_dict keys
- Changing model architecture (e.g., `convnext_base` → `convnext_large`) requires new training
- Config is saved in checkpoint, but architecture name may need to be inferred

**3. Virtual Environment:**
- **Always activate venv before running any scripts**: `source venv/bin/activate`
- Check activation with: `which python` (should point to venv/bin/python)
- If dependencies missing, reinstall: `pip install -r requirements.txt`

**4. CUDA Out of Memory:**
- Reduce `batch_size` (try 16, 8, or even 4)
- Enable gradient accumulation to maintain effective batch size
- Disable mixed precision (may help in rare cases): `config.training.use_amp = False`
- Use smaller model: `convnext_tiny` instead of `convnext_base`

**5. Wandb Issues:**
- First time: Run `wandb login` before training
- Offline mode: `export WANDB_MODE=offline`
- Disable completely: `--no_wandb` flag
- API key location: `~/.netrc` or environment variable `WANDB_API_KEY`

**6. Dataset Structure:**
- Class folder names **must match** `DataConfig.classes` exactly
- Case-sensitive: "Cordana" ≠ "cordana"
- All images must be in subdirectories (no images in root data/ folder)
- Verify structure with: `python verify_dataset.py --data_dir ./data/train`

**7. Image Formats:**
- Prefer JPG over PNG (faster loading, smaller size)
- Images can be any resolution (automatically resized to 224x224)
- Corrupted images will cause crashes - validate dataset first

**8. Reproducibility:**
- Seeds are set in [scripts/train.py:31-43](scripts/train.py#L31-L43)
- `torch.backends.cudnn.deterministic = True` makes training slower but reproducible
- Small variations (<0.5%) still possible due to non-deterministic GPU operations

## Performance Optimization

### Expected Performance Benchmarks

**Training Time (50 epochs, convnext_base, batch_size=32):**
- **RTX 4090** (24GB): ~15-20 min
- **RTX 4060** (8GB): ~35-45 min
- **RTX 3060** (12GB): ~30-40 min
- **RTX 2060** (6GB): ~50-60 min (batch_size=16)
- **CPU only**: ~3-4 hours (not recommended)

**Memory Requirements:**

| Model | Batch Size | VRAM Needed | Recommended GPU |
|-------|------------|-------------|-----------------|
| `convnext_tiny` | 32 | ~4GB | GTX 1660+ |
| `convnext_base` | 32 | ~6GB | RTX 3060+ |
| `convnext_base` | 64 | ~10GB | RTX 3080+ |
| `convnext_large` | 32 | ~10GB | RTX 3080+ |
| `convnext_large` | 64 | ~18GB | RTX 4090 |

**Inference Speed (single image):**
- GPU (batch_size=1): ~20-50ms/image
- GPU (batch_size=32): ~5-10ms/image (amortized)
- CPU: ~200-500ms/image

**Expected Accuracy (with proper dataset):**
- Small dataset (<500 imgs/class): 85-90%
- Medium dataset (500-2000 imgs/class): 90-95%
- Large dataset (>2000 imgs/class): 95-98%

### GPU Optimization Strategies

**1. Maximize Batch Size (Most Critical):**
```bash
# Find maximum batch size for your GPU through binary search
python scripts/train.py --data_dir ./data/train --batch_size 64 --quick_test
python scripts/train.py --data_dir ./data/train --batch_size 32 --quick_test  # If 64 OOM
python scripts/train.py --data_dir ./data/train --batch_size 16 --quick_test  # If 32 OOM
```

**2. Use Mixed Precision Training (AMP):**
Already enabled by default, provides ~2x speedup:
```python
config.training.use_amp = True  # Default, KEEP ENABLED
```

**3. Gradient Accumulation for Small GPUs:**
```python
# Simulate batch_size=64 with only 8GB VRAM
config.training.batch_size = 16
config.training.gradient_accumulation_steps = 4  # Effective batch_size = 64
```

**4. Optimize DataLoader:**
```python
config.data.num_workers = 4  # Set to CPU core count (max 8)
config.data.pin_memory = True  # Faster GPU transfer (default)
```

**5. Use Hardware-Specific Config (RTX 4060):**
```python
# Use optimized config from config/config_rtx4060.py
from config.config_rtx4060 import get_rtx4060_config

config = get_rtx4060_config()  # Pre-optimized for 8GB VRAM
# batch_size=32, use_amp=True, gradient_accumulation=1
```

### Hardware-Specific Configurations

**RTX 4060 (8GB VRAM) - Recommended Settings:**
```python
from config.config_rtx4060 import get_rtx4060_config

config = get_rtx4060_config()
# Pre-configured with:
# - batch_size=32 (optimal for 8GB)
# - use_amp=True (critical for memory)
# - model=convnext_base
# - num_workers=4
```

**Low VRAM GPUs (<6GB):**
```python
config = Config()
config.training.batch_size = 8
config.training.gradient_accumulation_steps = 4  # Effective = 32
config.model.name = "convnext_tiny"  # Smaller model
config.training.use_amp = True
config.data.image_size = (192, 192)  # Smaller images
```

**High-End GPUs (RTX 4090, A100):**
```python
config = Config()
config.training.batch_size = 64  # Or 128
config.model.name = "convnext_large"
config.training.use_amp = True
config.data.num_workers = 8
```

### Data Loading Optimization

**1. Cache Small Datasets in RAM:**
```python
# In scripts/train.py modify line 261
train_dataset = BananaDiseaseDataset(
    ...,
    cache_images=True  # Only if dataset < 5GB total
)
```

**2. Use SSD for Dataset Storage:**
- Store dataset on SSD (not HDD) for ~3x faster loading
- NVMe SSD provides best performance

**3. Optimal num_workers:**
```python
# Rule of thumb: num_workers = number of CPU cores (max 8)
config.data.num_workers = 4  # Good default
```

### Training Speed Improvements

**1. Reduce Validation Frequency:**
```python
config.logging.eval_interval = 2  # Validate every 2 epochs instead of 1
```

**2. Disable Wandb for Local Testing:**
```bash
python scripts/train.py --data_dir ./data/train --no_wandb
```

**3. Use Lighter Augmentation:**
```bash
# Heavy augmentation is slower (~20% overhead)
python scripts/train.py --data_dir ./data/train --augmentation light
```

**4. Reduce Logging Frequency:**
```python
config.logging.log_interval = 50  # Log every 50 batches vs 10
```

### Model Selection for Speed vs Accuracy

| Model | Speed | Accuracy | VRAM | Best For |
|-------|-------|----------|------|----------|
| `convnext_tiny` | ⚡⚡⚡ | ⭐⭐⭐ | 4GB | Fast prototyping |
| `convnext_small` | ⚡⚡ | ⭐⭐⭐⭐ | 5GB | Good balance |
| `convnext_base` | ⚡⚡ | ⭐⭐⭐⭐ | 6GB | **Recommended** |
| `convnext_large` | ⚡ | ⭐⭐⭐⭐⭐ | 10GB | Maximum accuracy |
| `efficientnetv2_m` | ⚡⚡⚡ | ⭐⭐⭐⭐ | 5GB | Best efficiency |

**Switch to EfficientNet for Speed:**
```bash
python scripts/train.py --data_dir ./data/train --model efficientnetv2_m
```

### Environment Variables for Performance

```bash
# Enable CUDA optimizations
export CUDA_LAUNCH_BLOCKING=0

# Optimize memory allocation (helps with fragmentation)
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# Use TensorFloat32 for RTX 30xx+ (extra 20% speed)
export NVIDIA_TF32_OVERRIDE=1

# Set optimal thread count
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
```

### Profiling Performance

**Monitor GPU Utilization:**
```bash
# Run in separate terminal during training
watch -n 1 nvidia-smi

# GPU utilization should be >80%
# If <50%, increase batch_size or num_workers
```

**Quick Performance Diagnostic:**
```bash
# 1. Check GPU is detected
python check_system.py

# 2. Run quick test to measure speed
time python scripts/train.py --data_dir ./data/train --quick_test --no_wandb

# 3. Monitor memory during training
nvidia-smi dmon -s mu
```

### Performance Checklist

Before full training run, verify:
- [ ] GPU detected: `nvidia-smi` shows your GPU
- [ ] Mixed precision enabled: `config.training.use_amp = True`
- [ ] Batch size maximized for your GPU (test with `--quick_test`)
- [ ] Dataset on SSD (not HDD)
- [ ] `num_workers = 4` (or CPU core count)
- [ ] `pin_memory = True` for GPU training
- [ ] Wandb disabled for testing: `--no_wandb`
- [ ] Using hardware-specific config if available (e.g., `get_rtx4060_config()`)

### CPU Training Optimization

If GPU unavailable:
```bash
python scripts/train.py \
    --data_dir ./data/train \
    --device cpu \
    --model convnext_tiny \
    --batch_size 8 \
    --epochs 30 \
    --no_wandb
```

**CPU-specific settings:**
```python
import torch
torch.set_num_threads(8)  # Use all CPU cores

config.data.num_workers = 0  # Avoid DataLoader overhead
config.training.use_amp = False  # AMP only works on GPU
```

## Environment

**Python Version:** 3.13 (see [pyvenv.cfg](pyvenv.cfg))
**PyTorch Version:** 2.0+ required
**CUDA:** 11.7+ recommended for GPU support

**Hardware Tested:**
- NVIDIA RTX 4060 (8GB) - Primary development GPU
- Apple Silicon (M1/M2/M3/M4) - Full MPS support
- CPU training supported but not recommended

---

## Apple Silicon (M1/M2/M3/M4) Support

**Quick Start:** See [GUIA_APPLE_SILICON.md](GUIA_APPLE_SILICON.md) for complete Apple Silicon guide.

### Key Differences for Mac Users

| Setting | NVIDIA (CUDA) | Apple Silicon (MPS) |
|---------|---------------|---------------------|
| Device | `cuda` | **`mps`** |
| Mixed Precision | `use_amp=True` | **`use_amp=False`** (not supported) |
| num_workers | 4-8 | **0** (best performance) |
| pin_memory | True | **False** (not applicable) |

### Using Pre-configured Settings

```python
from config.config_apple_silicon import get_apple_silicon_config

# Auto-detect your chip (M1/M2/M3/M4/M4 Pro/M4 Max)
config = get_apple_silicon_config("auto")

# Or specify manually
config = get_apple_silicon_config("m4")
```

### Training on Mac

```bash
# Basic training
python scripts/train.py --device mps --data_dir ./data/train

# With optimized config
python scripts/train.py \
    --device mps \
    --batch_size 32 \
    --model convnext_base \
    --no_amp  # Critical for MPS
```

### Performance by Chip

- **M1** (8GB): ~70% of RTX 4060 speed, batch_size=16
- **M2** (8GB): ~80% of RTX 4060 speed, batch_size=20
- **M3** (8GB): ~85% of RTX 4060 speed, batch_size=24
- **M4** (16GB): ~90% of RTX 4060 speed, batch_size=32
- **M4 Pro** (24GB): ~110% of RTX 4060 speed (faster!), batch_size=48
- **M4 Max** (36GB+): ~140% of RTX 4060 speed (much faster!), batch_size=64

### Verify MPS Availability

```bash
python -c "import torch; print(f'MPS available: {torch.backends.mps.is_available()}')"
```

**Requirements:**
- macOS 12.3 or later
- PyTorch 1.12 or later

For complete Apple Silicon documentation, see [GUIA_APPLE_SILICON.md](GUIA_APPLE_SILICON.md).

---

## CPU Training (No GPU)

**Quick Start:** See [GUIA_CPU.md](GUIA_CPU.md) for complete CPU training guide.

CPU training is **fully supported** but ~10-20x slower than GPU.

### Quick Start for CPU

```bash
# Fast mode (1-2 hours, 20 epochs)
python scripts/train.py \
    --device cpu \
    --model mobilenetv3_small_100 \
    --batch_size 8 \
    --epochs 20 \
    --no_amp \
    --no_wandb

# Standard mode (3-4 hours, 30 epochs)
python scripts/train.py \
    --device cpu \
    --model efficientnet_b0 \
    --batch_size 8 \
    --epochs 30 \
    --no_amp \
    --no_wandb
```

### Using Pre-configured CPU Settings

```python
from config.config_cpu import get_cpu_config

# Fast (1-2 hours): mobilenetv3_small_100
config = get_cpu_config("fast")

# Standard (3-4 hours): efficientnet_b0
config = get_cpu_config("standard")

# Accurate (6-8 hours): convnext_tiny
config = get_cpu_config("accurate")
```

### Critical Settings for CPU

| Setting | Value | Why |
|---------|-------|-----|
| `device` | `"cpu"` | Use CPU |
| `use_amp` | `False` | AMP only works on GPU |
| `num_workers` | `0` | **Critical** - avoid worker conflicts |
| `pin_memory` | `False` | Not applicable on CPU |
| `batch_size` | `4-8` | Small for CPU memory |
| Model | `mobilenetv3_small_100` or `efficientnet_b0` | Smaller = faster |

### Training Times (30 epochs, 8 CPU cores)

- **mobilenetv3_small_100**: 1.5-3 hours ⭐ Fastest
- **efficientnet_b0**: 3-4 hours ✅ Recommended
- **convnext_tiny**: 5-6 hours ⚠️ Slow
- **convnext_base**: 8-10 hours ❌ Not recommended

### Free GPU Alternatives

If CPU is too slow, consider free GPU options:
- **Google Colab**: Free Tesla T4 GPU (~12 hours/day)
- **Kaggle Notebooks**: Free Tesla P100 GPU
- Both provide ~20x speedup vs CPU

For complete CPU documentation, see [GUIA_CPU.md](GUIA_CPU.md).

---

## Optimization Tools (NEW)

**Quick Start:** See [QUICK_START_OPTIMIZATION.md](QUICK_START_OPTIMIZATION.md) for complete optimization workflow.

### 1. Dataset Analysis
```bash
python scripts/analyze_dataset.py --data_dir ./data/train --output_dir ./analysis
```
- Detects corrupted images, duplicates, quality issues
- Analyzes class distribution and balance
- Generates recommendations and visualizations

### 2. Auto Configuration
```bash
python scripts/auto_config.py --data_dir ./data/train --output config_optimized.yaml
```
- Automatically selects optimal model based on dataset size
- Adjusts batch size for available GPU VRAM
- Configures augmentation level and hyperparameters

### 3. Dataset Cleaning
```bash
# Dry run (shows what would be done)
python scripts/clean_dataset.py --data_dir ./data/train --dry_run

# Real cleanup
python scripts/clean_dataset.py --data_dir ./data/train --remove_quality_issues

# With class balancing
python scripts/clean_dataset.py --data_dir ./data/train --balance_classes
```
- Removes corrupted and duplicate images
- Optionally balances classes
- Creates backup before making changes

### 4. Experiment Comparison
```bash
python scripts/compare_experiments.py \
    --checkpoint_dirs ./checkpoints/exp1 ./checkpoints/exp2 ./checkpoints/exp3 \
    --output_dir ./comparison
```
- Compares multiple training experiments
- Analyzes overfitting patterns
- Generates comparison visualizations

### 5. Ensemble Prediction
```bash
python scripts/ensemble_predict.py \
    --checkpoints model1.pth model2.pth model3.pth \
    --data_dir ./data/test \
    --method average \
    --output ensemble_results.json
```
- Combines multiple models for +1-3% accuracy
- Supports average (probability) and voting methods

**Complete Optimization Pipeline:**
```bash
# 1. Analyze dataset
python scripts/analyze_dataset.py --data_dir ./data/train --output_dir ./analysis

# 2. Clean dataset (review recommendations first)
python scripts/clean_dataset.py --data_dir ./data/train

# 3. Generate optimal config
python scripts/auto_config.py --data_dir ./data/train --output config_optimized.yaml

# 4. Train with optimized config
python scripts/train.py --config config_optimized.yaml

# 5. Compare multiple experiments (if you trained several)
python scripts/compare_experiments.py --checkpoint_dirs ./checkpoints/* --output_dir ./comparison

# 6. Ensemble for maximum accuracy
python scripts/ensemble_predict.py --checkpoints *.pth --data_dir ./data/test
```

---
