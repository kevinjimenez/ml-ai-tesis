# 🏗️ Arquitectura del Proyecto - Clasificador de Enfermedades de Banano

## 📌 Visión General

Este documento explica cómo están organizados todos los archivos del proyecto y cómo se conectan entre sí durante el entrenamiento y la evaluación.

---

## 🎯 Archivo Principal de Ejecución

### `scripts/train.py` - Punto de Entrada Principal

Este es el **archivo principal** que ejecuta todo el pipeline de entrenamiento.

**Ubicación**: [`scripts/train.py`](scripts/train.py)

**Función**: Coordina todos los componentes para entrenar el modelo.

**Uso básico**:
```bash
python scripts/train.py \
    --data_dir ./data/train \
    --model convnext_base \
    --batch_size 32 \
    --epochs 50 \
    --device mps  # o cuda, o cpu
```

---

## 🔄 Flujo de Ejecución Completo

```
┌─────────────────────────────────────────────────────────────────┐
│                    scripts/train.py (INICIO)                    │
│                                                                 │
│  1. Parse argumentos de línea de comando                       │
│  2. Crear configuración (Config object)                        │
│  3. Crear datasets y dataloaders                               │
│  4. Crear modelo                                               │
│  5. Crear trainer                                              │
│  6. Ejecutar entrenamiento                                     │
└─────────────────────────────────────────────────────────────────┘
                              |
                              v
        ┌─────────────────────────────────────────┐
        │     PASO 1: Configuración               │
        │                                         │
        │  config/config.py                       │
        │  - Config (dataclass principal)         │
        │  - DataConfig                           │
        │  - ModelConfig                          │
        │  - TrainingConfig                       │
        │  - LoggingConfig                        │
        │                                         │
        │  Configs específicos de hardware:       │
        │  - config/config_apple_silicon.py       │
        │  - config/config_cpu.py                 │
        │  - config/config_rtx4060.py             │
        └─────────────────────────────────────────┘
                              |
                              v
        ┌─────────────────────────────────────────┐
        │     PASO 2: Carga de Datos              │
        │                                         │
        │  data/dataset.py                        │
        │  - BananaDiseaseDataset                 │
        │    * __init__(): Escanea carpetas       │
        │    * __getitem__(): Carga imagen        │
        │                                         │
        │  data/augmentation.py                   │
        │  - get_transforms()                     │
        │    * train: RandomResizedCrop,          │
        │             HorizontalFlip, etc.        │
        │    * val/test: Solo Resize + Normalize  │
        └─────────────────────────────────────────┘
                              |
                              v
        ┌─────────────────────────────────────────┐
        │     PASO 3: Creación del Modelo         │
        │                                         │
        │  models/classifier.py                   │
        │  - BananaClassifier                     │
        │    * timm.create_model() ──────────┐    │
        │    * Custom head (opcional)        │    │
        │                                    │    │
        │  models/ensemble.py                │    │
        │  - EnsembleClassifier (múltiples)  │    │
        │                                    v    │
        │                              timm library│
        │                         (pretrained models)│
        └─────────────────────────────────────────┘
                              |
                              v
        ┌─────────────────────────────────────────┐
        │     PASO 4: Entrenamiento               │
        │                                         │
        │  training/trainer.py                    │
        │  - Trainer                              │
        │    * train(): Loop principal            │
        │      - train_epoch()                    │
        │      - validate()                       │
        │      - save_checkpoint()                │
        │                                         │
        │  training/losses.py                     │
        │  - LabelSmoothingCrossEntropy           │
        │  - FocalLoss                            │
        │                                         │
        │  training/metrics.py                    │
        │  - Accuracy, Precision, Recall, F1      │
        │                                         │
        │  training/mixup.py                      │
        │  - Mixup, CutMix augmentation           │
        └─────────────────────────────────────────┘
                              |
                              v
        ┌─────────────────────────────────────────┐
        │     PASO 5: Logging y Monitoreo         │
        │                                         │
        │  utils/logger.py                        │
        │  - WandBLogger (opcional)               │
        │  - TensorBoardLogger                    │
        │                                         │
        │  utils/checkpointing.py                 │
        │  - save_checkpoint()                    │
        │  - load_checkpoint()                    │
        └─────────────────────────────────────────┘
                              |
                              v
        ┌─────────────────────────────────────────┐
        │     SALIDA: Modelo Entrenado            │
        │                                         │
        │  checkpoints/                           │
        │  ├── best_model.pth                     │
        │  ├── last_model.pth                     │
        │  └── epoch_N.pth                        │
        │                                         │
        │  logs/                                  │
        │  ├── training.log                       │
        │  └── tensorboard/                       │
        └─────────────────────────────────────────┘
```

---

## 📁 Estructura de Directorios y Archivos

```
banana_disease_classifier/
│
├── scripts/                    # Scripts ejecutables
│   ├── train.py               ⭐ PRINCIPAL - Entrenamiento
│   ├── evaluate.py            📊 Evaluación en test set
│   ├── analyze_dataset.py     🔍 Análisis de datos
│   ├── clean_dataset.py       🧹 Limpieza de datos
│   ├── auto_config.py         ⚙️ Generación de config
│   ├── ensemble_predict.py    🎯 Predicción con ensemble
│   └── compare_experiments.py 📈 Comparar experimentos
│
├── config/                     # Configuraciones
│   ├── config.py              📋 Configs base (dataclasses)
│   ├── config_apple_silicon.py 🍎 Configs para Mac M1/M2/M3/M4
│   ├── config_cpu.py          💻 Configs para CPU
│   └── config_rtx4060.py      🎮 Configs para RTX 4060
│
├── data/                       # Módulos de datos
│   ├── dataset.py             📦 BananaDiseaseDataset
│   ├── augmentation.py        🔄 Transformaciones y augmentation
│   └── utils.py               🛠️ Utilidades para datos
│
├── models/                     # Arquitecturas de modelos
│   ├── classifier.py          🧠 BananaClassifier (timm)
│   ├── ensemble.py            🎯 EnsembleClassifier
│   └── custom_heads.py        🎨 Classification heads personalizados
│
├── training/                   # Lógica de entrenamiento
│   ├── trainer.py             🚀 Trainer (loop principal)
│   ├── losses.py              📉 Loss functions
│   ├── metrics.py             📊 Métricas (accuracy, F1, etc.)
│   ├── mixup.py               🎨 Mixup/CutMix augmentation
│   └── scheduler.py           📈 Learning rate schedulers
│
├── evaluation/                 # Evaluación y análisis
│   ├── evaluator.py           🎯 Evaluación en test set
│   ├── interpretability.py    🔍 GradCAM, Integrated Gradients
│   └── metrics.py             📊 Métricas de evaluación
│
└── utils/                      # Utilidades generales
    ├── logger.py              📝 Logging (WandB, TensorBoard)
    ├── checkpointing.py       💾 Guardar/cargar checkpoints
    ├── visualization.py       📊 Visualizaciones
    └── device.py              🖥️ Gestión de dispositivos (CUDA/MPS/CPU)
```

---

## 🔗 Conexiones Entre Componentes

### 1. `scripts/train.py` → `config/config.py`

**¿Qué hace?**
`train.py` crea un objeto `Config` que contiene todos los parámetros de entrenamiento.

**Código en train.py**:
```python
from config.config import Config

# Crear config desde argumentos
config = Config()
config.device = args.device
config.model.name = args.model
config.training.batch_size = args.batch_size
config.training.epochs = args.epochs
# ... etc
```

**O alternativamente** (usando configs específicos de hardware):
```python
from config.config_apple_silicon import get_apple_silicon_config

# Auto-detecta M1/M2/M3/M4
config = get_apple_silicon_config("auto")
```

**Archivo**: [config/config.py:13-108](config/config.py#L13-L108)

---

### 2. `scripts/train.py` → `data/dataset.py` + `data/augmentation.py`

**¿Qué hace?**
Crea los datasets de entrenamiento y validación con transformaciones apropiadas.

**Código en train.py**:
```python
from data.dataset import BananaDiseaseDataset
from data.augmentation import get_transforms

# Transformaciones
train_transforms = get_transforms(
    mode="train",
    image_size=(224, 224),
    augmentation_level="medium"  # light/medium/heavy
)

val_transforms = get_transforms(
    mode="val",
    image_size=(224, 224)
)

# Datasets
train_dataset = BananaDiseaseDataset(
    root_dir="./data/train",
    transform=train_transforms,
    classes=["cordana", "healthy", "pestalotiopsis", "sigatoka"]
)

val_dataset = BananaDiseaseDataset(
    root_dir="./data/val",
    transform=val_transforms,
    classes=["cordana", "healthy", "pestalotiopsis", "sigatoka"]
)

# DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0,  # 0 para MPS/CPU
    pin_memory=False
)
```

**Archivos**:
- [data/dataset.py:15-89](data/dataset.py#L15-L89)
- [data/augmentation.py:10-150](data/augmentation.py#L10-L150)

---

### 3. `scripts/train.py` → `models/classifier.py` → `timm`

**¿Qué hace?**
Crea el modelo de clasificación usando arquitecturas preentrenadas de `timm`.

**Código en train.py**:
```python
from models.classifier import BananaClassifier

# Crear modelo
model = BananaClassifier(
    model_name="convnext_base",
    num_classes=4,
    pretrained=True,
    drop_rate=0.2
)
```

**Dentro de classifier.py**:
```python
import timm

class BananaClassifier(nn.Module):
    def __init__(self, model_name, num_classes, pretrained=True):
        super().__init__()

        # Cargar modelo preentrenado de timm
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0  # Sin clasificador
        )

        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(backbone_features, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)
```

**¿Qué es timm?**
`timm` (PyTorch Image Models) es una librería con cientos de modelos preentrenados:
- ConvNeXt (usado por defecto)
- EfficientNet
- Swin Transformer
- ViT (Vision Transformer)
- ResNet, etc.

**Archivos**:
- [models/classifier.py:12-120](models/classifier.py#L12-L120)

---

### 4. `scripts/train.py` → `training/trainer.py`

**¿Qué hace?**
El `Trainer` contiene el loop de entrenamiento principal.

**Código en train.py**:
```python
from training.trainer import Trainer

# Crear trainer
trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    config=config,
    device=config.device
)

# Entrenar
trainer.train()
```

**Dentro de trainer.py**:
```python
class Trainer:
    def train(self):
        for epoch in range(self.config.training.epochs):
            # 1. Entrenar una época
            train_loss, train_acc = self.train_epoch()

            # 2. Validar
            val_loss, val_acc = self.validate()

            # 3. Actualizar learning rate
            self.scheduler.step()

            # 4. Guardar checkpoint si mejora
            if val_acc > self.best_val_acc:
                self.save_checkpoint("best_model.pth")
                self.best_val_acc = val_acc

            # 5. Early stopping
            if no_improvement_for_N_epochs:
                break

    def train_epoch(self):
        self.model.train()
        for batch in self.train_loader:
            images, labels = batch

            # Forward pass
            outputs = self.model(images)
            loss = self.loss_fn(outputs, labels)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Métricas
            acc = calculate_accuracy(outputs, labels)

        return avg_loss, avg_acc

    def validate(self):
        self.model.eval()
        with torch.no_grad():
            for batch in self.val_loader:
                images, labels = batch
                outputs = self.model(images)
                loss = self.loss_fn(outputs, labels)
                acc = calculate_accuracy(outputs, labels)

        return avg_loss, avg_acc
```

**Archivos**:
- [training/trainer.py:20-350](training/trainer.py#L20-L350)

---

### 5. `training/trainer.py` → `training/losses.py`, `training/metrics.py`, `training/mixup.py`

**¿Qué hacen?**
Componentes utilizados por el Trainer durante entrenamiento.

**Loss Functions** ([training/losses.py](training/losses.py)):
```python
from training.losses import LabelSmoothingCrossEntropy

loss_fn = LabelSmoothingCrossEntropy(smoothing=0.1)
```

**Métricas** ([training/metrics.py](training/metrics.py)):
```python
from training.metrics import calculate_accuracy, compute_metrics

# Durante entrenamiento
acc = calculate_accuracy(outputs, labels)

# Después de validación
metrics = compute_metrics(all_predictions, all_labels)
# → {'accuracy': 0.95, 'precision': 0.94, 'recall': 0.96, 'f1': 0.95}
```

**Mixup/CutMix** ([training/mixup.py](training/mixup.py)):
```python
from training.mixup import Mixup

mixup_fn = Mixup(mixup_alpha=0.2, cutmix_alpha=1.0)

# Aplicar durante entrenamiento
images, labels = mixup_fn(images, labels)
```

---

### 6. `training/trainer.py` → `utils/logger.py`

**¿Qué hace?**
Registra métricas en WandB o TensorBoard durante entrenamiento.

**Código en trainer.py**:
```python
from utils.logger import WandBLogger, TensorBoardLogger

# Inicializar logger
logger = WandBLogger(project="banana-disease", name="experiment_1")

# Durante entrenamiento
logger.log({
    "epoch": epoch,
    "train_loss": train_loss,
    "train_acc": train_acc,
    "val_loss": val_loss,
    "val_acc": val_acc,
    "learning_rate": current_lr
})
```

**Archivos**:
- [utils/logger.py:10-180](utils/logger.py#L10-L180)

---

### 7. `training/trainer.py` → `utils/checkpointing.py`

**¿Qué hace?**
Guarda y carga checkpoints del modelo.

**Código en trainer.py**:
```python
from utils.checkpointing import save_checkpoint, load_checkpoint

# Guardar
save_checkpoint(
    filepath="./checkpoints/best_model.pth",
    model=model,
    optimizer=optimizer,
    scheduler=scheduler,
    epoch=epoch,
    metrics={'val_acc': 0.95}
)

# Cargar
checkpoint = load_checkpoint("./checkpoints/best_model.pth", model, optimizer)
start_epoch = checkpoint['epoch']
best_val_acc = checkpoint['metrics']['val_acc']
```

**Archivos**:
- [utils/checkpointing.py:8-120](utils/checkpointing.py#L8-L120)

---

## 🛠️ Scripts Auxiliares (Uso Separado)

Estos scripts se ejecutan **antes** o **después** de `train.py`, no durante.

### 1. `scripts/analyze_dataset.py` - ANTES de entrenar

**Propósito**: Analizar calidad del dataset.

**Uso**:
```bash
python scripts/analyze_dataset.py \
    --data_dir ./data/train \
    --output_dir ./analysis
```

**Salida**:
- `./analysis/dataset_analysis.json` (estadísticas)
- `./analysis/recommendations.txt` (recomendaciones)
- `./analysis/class_distribution.png` (gráfico)

**Conexión**: Los resultados informan decisiones de configuración.

---

### 2. `scripts/clean_dataset.py` - ANTES de entrenar

**Propósito**: Eliminar duplicados e imágenes corruptas.

**Uso**:
```bash
# Dry run (solo mostrar)
python scripts/clean_dataset.py --data_dir ./data/train --dry_run

# Limpieza real
python scripts/clean_dataset.py --data_dir ./data/train
```

**Salida**:
- Dataset limpio (modificado in-place)
- Backup en `./data/train_backup`
- Reporte en `./data/train_cleaning_report.json`

---

### 3. `scripts/auto_config.py` - ANTES de entrenar

**Propósito**: Generar configuración óptima según dataset y hardware.

**Uso**:
```bash
python scripts/auto_config.py \
    --data_dir ./data/train \
    --output config_optimized.yaml
```

**Salida**:
- `config_optimized.yaml` (configuración óptima)

**Conexión**: Este config se puede usar con `train.py --config config_optimized.yaml`

---

### 4. `scripts/evaluate.py` - DESPUÉS de entrenar

**Propósito**: Evaluar modelo en test set.

**Uso**:
```bash
python scripts/evaluate.py \
    --checkpoint ./checkpoints/best_model.pth \
    --data_dir ./data/test \
    --use_tta \
    --output_dir ./evaluation
```

**Salida**:
- `./evaluation/metrics.json` (accuracy, precision, recall, F1)
- `./evaluation/confusion_matrix.png` (matriz de confusión)
- `./evaluation/classification_report.txt` (reporte detallado)

**Conexión**: Usa el modelo entrenado por `train.py`.

---

### 5. `scripts/ensemble_predict.py` - DESPUÉS de entrenar múltiples modelos

**Propósito**: Combinar predicciones de múltiples modelos.

**Uso**:
```bash
python scripts/ensemble_predict.py \
    --checkpoints \
        ./checkpoints/model1/best_model.pth \
        ./checkpoints/model2/best_model.pth \
        ./checkpoints/model3/best_model.pth \
    --data_dir ./data/test \
    --method average
```

**Salida**:
- Predicciones ensemble
- Comparación de rendimiento individual vs ensemble

---

### 6. `scripts/compare_experiments.py` - DESPUÉS de entrenar múltiples experimentos

**Propósito**: Comparar diferentes entrenamientos.

**Uso**:
```bash
python scripts/compare_experiments.py \
    --checkpoint_dirs ./checkpoints/* \
    --output_dir ./comparison
```

**Salida**:
- Gráficos comparativos de learning curves
- Tabla de comparación de métricas
- Detección de overfitting

---

## 📊 Flujo de Datos Durante Entrenamiento

```
┌─────────────────────┐
│  Dataset en disco   │
│  data/train/        │
│  ├── cordana/       │
│  ├── healthy/       │
│  ├── pestalotiopsis/│
│  └── sigatoka/      │
└─────────────────────┘
          |
          v
┌──────────────────────────────┐
│  BananaDiseaseDataset        │
│  (data/dataset.py)           │
│                              │
│  - Escanea carpetas          │
│  - Lista todas las imágenes  │
└──────────────────────────────┘
          |
          v
┌──────────────────────────────┐
│  Transformations             │
│  (data/augmentation.py)      │
│                              │
│  Train:                      │
│  - RandomResizedCrop         │
│  - HorizontalFlip            │
│  - ColorJitter               │
│  - Normalize                 │
│                              │
│  Val/Test:                   │
│  - Resize                    │
│  - Normalize                 │
└──────────────────────────────┘
          |
          v
┌──────────────────────────────┐
│  DataLoader                  │
│  (PyTorch)                   │
│                              │
│  - Batch size: 32            │
│  - Shuffle: True (train)     │
│  - num_workers: 0 (MPS/CPU)  │
└──────────────────────────────┘
          |
          v
┌──────────────────────────────┐
│  Mixup/CutMix (opcional)     │
│  (training/mixup.py)         │
│                              │
│  - Mezcla imágenes           │
│  - Mezcla labels             │
└──────────────────────────────┘
          |
          v
┌──────────────────────────────┐
│  Model Forward Pass          │
│  (models/classifier.py)      │
│                              │
│  input: [batch, 3, 224, 224] │
│    ↓                         │
│  backbone (timm)             │
│    ↓                         │
│  features: [batch, 1024]     │
│    ↓                         │
│  classifier head             │
│    ↓                         │
│  output: [batch, 4]          │
└──────────────────────────────┘
          |
          v
┌──────────────────────────────┐
│  Loss Calculation            │
│  (training/losses.py)        │
│                              │
│  - CrossEntropy              │
│  - Label Smoothing           │
│  - Focal Loss (opcional)     │
└──────────────────────────────┘
          |
          v
┌──────────────────────────────┐
│  Backward Pass               │
│  (PyTorch autograd)          │
│                              │
│  - loss.backward()           │
│  - Calculate gradients       │
└──────────────────────────────┘
          |
          v
┌──────────────────────────────┐
│  Optimizer Step              │
│  (PyTorch optim)             │
│                              │
│  - AdamW                     │
│  - Update weights            │
└──────────────────────────────┘
          |
          v
┌──────────────────────────────┐
│  Metrics Calculation         │
│  (training/metrics.py)       │
│                              │
│  - Accuracy                  │
│  - Precision/Recall/F1       │
└──────────────────────────────┘
          |
          v
┌──────────────────────────────┐
│  Logging                     │
│  (utils/logger.py)           │
│                              │
│  - WandB / TensorBoard       │
│  - Console output            │
└──────────────────────────────┘
          |
          v
┌──────────────────────────────┐
│  Checkpointing               │
│  (utils/checkpointing.py)    │
│                              │
│  - Save best model           │
│  - Save last model           │
└──────────────────────────────┘
```

---

## 🎯 Resumen de Conexiones Principales

| Script | Importa de | Para qué |
|--------|-----------|----------|
| `train.py` | `config/config.py` | Parámetros de entrenamiento |
| `train.py` | `data/dataset.py` | Cargar imágenes |
| `train.py` | `data/augmentation.py` | Transformaciones |
| `train.py` | `models/classifier.py` | Crear modelo |
| `train.py` | `training/trainer.py` | Loop de entrenamiento |
| `trainer.py` | `training/losses.py` | Funciones de pérdida |
| `trainer.py` | `training/metrics.py` | Calcular métricas |
| `trainer.py` | `training/mixup.py` | Augmentation avanzado |
| `trainer.py` | `utils/logger.py` | Logging WandB/TensorBoard |
| `trainer.py` | `utils/checkpointing.py` | Guardar/cargar modelos |
| `classifier.py` | `timm` (externo) | Modelos preentrenados |
| `augmentation.py` | `albumentations` (externo) | Transformaciones |

---

## 🚀 Pipeline Completo de Principio a Fin

### 1. Preparación (una vez)

```bash
# 1.1 Analizar dataset
python scripts/analyze_dataset.py --data_dir ./data/train --output_dir ./analysis

# 1.2 Limpiar dataset (opcional)
python scripts/clean_dataset.py --data_dir ./data/train

# 1.3 Generar configuración óptima
python scripts/auto_config.py --data_dir ./data/train --output config_optimized.yaml
```

### 2. Entrenamiento

```bash
# 2.1 Quick test (5 epochs)
python scripts/train.py \
    --data_dir ./data/train \
    --model convnext_base \
    --batch_size 32 \
    --epochs 5 \
    --device mps \
    --quick_test \
    --no_wandb

# 2.2 Entrenamiento completo
python scripts/train.py \
    --data_dir ./data/train \
    --model convnext_base \
    --batch_size 32 \
    --epochs 50 \
    --device mps \
    --experiment_name mi_experimento
```

### 3. Evaluación

```bash
# 3.1 Evaluar en test set
python scripts/evaluate.py \
    --checkpoint ./checkpoints/best_model.pth \
    --data_dir ./data/test \
    --use_tta \
    --output_dir ./evaluation
```

### 4. Optimización Avanzada (opcional)

```bash
# 4.1 Entrenar múltiples modelos
python scripts/train.py --model convnext_base --experiment_name exp1
python scripts/train.py --model efficientnetv2_m --experiment_name exp2
python scripts/train.py --model swin_base_patch4_window7_224 --experiment_name exp3

# 4.2 Comparar experimentos
python scripts/compare_experiments.py \
    --checkpoint_dirs ./checkpoints/exp* \
    --output_dir ./comparison

# 4.3 Ensemble
python scripts/ensemble_predict.py \
    --checkpoints \
        ./checkpoints/exp1/best_model.pth \
        ./checkpoints/exp2/best_model.pth \
        ./checkpoints/exp3/best_model.pth \
    --data_dir ./data/test
```

---

## 💡 Puntos Clave para Entender el Proyecto

### 1. Separación de Responsabilidades

- **`scripts/`**: Puntos de entrada (CLI)
- **`config/`**: Configuración
- **`data/`**: Carga y procesamiento de datos
- **`models/`**: Arquitecturas de redes neuronales
- **`training/`**: Lógica de entrenamiento
- **`evaluation/`**: Evaluación y análisis
- **`utils/`**: Utilidades generales

### 2. Flujo de Ejecución

```
Preparación → Entrenamiento → Evaluación → Optimización
     ↓              ↓              ↓              ↓
 analyze       train.py      evaluate.py    ensemble
  clean                                      compare
auto_config
```

### 3. Dependencias Principales

- **PyTorch**: Framework de deep learning
- **timm**: Modelos preentrenados
- **albumentations**: Data augmentation
- **wandb**: Logging y monitoreo (opcional)
- **tensorboard**: Logging alternativo

### 4. Hardware Support

- **NVIDIA GPU**: `device="cuda"`, `use_amp=True`
- **Apple Silicon**: `device="mps"`, `use_amp=False`, `num_workers=0`
- **CPU**: `device="cpu"`, `use_amp=False`, `num_workers=0`

---

## 📚 Guías Relacionadas

Para más detalles sobre cada aspecto:

- **Inicio rápido**: [EMPEZAR_AQUI.md](EMPEZAR_AQUI.md)
- **Optimización**: [OPTIMIZATION_GUIDE.md](OPTIMIZATION_GUIDE.md)
- **Quick start**: [QUICK_START_OPTIMIZATION.md](QUICK_START_OPTIMIZATION.md)
- **Apple Silicon**: [GUIA_APPLE_SILICON.md](GUIA_APPLE_SILICON.md)
- **CPU training**: [GUIA_CPU.md](GUIA_CPU.md)
- **Resumen final**: [RESUMEN_FINAL.md](RESUMEN_FINAL.md)
- **Documentación técnica**: [CLAUDE.md](CLAUDE.md)

---

## 🆘 Preguntas Frecuentes

### ¿Cuál archivo ejecuto para entrenar?

**Respuesta**: `scripts/train.py`

```bash
python scripts/train.py --data_dir ./data/train --device mps
```

### ¿Cómo se cargan las imágenes?

**Respuesta**: `BananaDiseaseDataset` (en `data/dataset.py`) escanea las carpetas y carga imágenes on-the-fly con `PIL.Image.open()`.

### ¿Dónde se define el modelo?

**Respuesta**: `models/classifier.py` crea el modelo usando `timm.create_model()`.

### ¿Dónde está el loop de entrenamiento?

**Respuesta**: `training/trainer.py` en el método `train()` y `train_epoch()`.

### ¿Cómo se guardan los checkpoints?

**Respuesta**: `utils/checkpointing.py` con `save_checkpoint()`, llamado desde `trainer.py`.

### ¿Puedo usar Wandb?

**Respuesta**: Sí, activa con `--use_wandb` en `train.py`. Implementado en `utils/logger.py`.

### ¿Cómo funcionan las transformaciones?

**Respuesta**: `data/augmentation.py` define transformaciones usando `albumentations`. Se aplican en `BananaDiseaseDataset.__getitem__()`.

### ¿Qué hace `auto_config.py`?

**Respuesta**: Analiza tu dataset y hardware, genera `config_optimized.yaml` con parámetros óptimos.

### ¿Ensemble mejora el accuracy?

**Respuesta**: Sí, típicamente +1-3%. Usa `ensemble_predict.py` para combinar múltiples modelos.

---

## 🎓 Conclusión

Este proyecto está organizado de manera modular:

1. **Scripts** (`scripts/`) orquestan el proceso
2. **Config** (`config/`) centraliza parámetros
3. **Data** (`data/`) maneja datasets
4. **Models** (`models/`) define arquitecturas
5. **Training** (`training/`) implementa el loop de entrenamiento
6. **Utils** (`utils/`) provee funcionalidades auxiliares

**El archivo principal es `scripts/train.py`**, que coordina todos los demás componentes para entrenar el modelo de clasificación de enfermedades de banano.

Para ejecutar el proyecto completo automáticamente, usa:

```bash
./run_pipeline.sh
```

O sigue la guía paso a paso en [EMPEZAR_AQUI.md](EMPEZAR_AQUI.md).

---

**¿Tienes más preguntas sobre la arquitectura?** Consulta las guías específicas enlazadas arriba o revisa el código fuente con los números de línea indicados.
