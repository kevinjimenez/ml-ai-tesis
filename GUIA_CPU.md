# 💻 Guía para Entrenar sin GPU (Solo CPU)

Si no tienes GPU disponible (ni NVIDIA ni Apple Silicon), aún puedes entrenar el modelo usando **solo CPU**. Será más lento, pero completamente funcional.

---

## ⚠️ Qué Esperar

### Velocidad de Entrenamiento

| Hardware | Tiempo (50 epochs, convnext_base) | Velocidad Relativa |
|----------|-----------------------------------|-------------------|
| RTX 4060 (GPU) | 35-45 min | **100%** (base) |
| M4 (Apple Silicon) | 40-50 min | ~90% |
| **CPU (8 cores)** | **3-4 horas** | ~10-15% |
| **CPU (4 cores)** | **6-8 horas** | ~5-8% |

**Conclusión:** CPU es **10-20x más lento** que GPU, pero funciona.

---

## ✅ Configuración para CPU

### Opción 1: Usar Script de Entrenamiento Directo

```bash
python scripts/train.py \
    --device cpu \
    --data_dir ./data/train \
    --model convnext_tiny \
    --batch_size 8 \
    --epochs 30 \
    --no_wandb
```

**Ajustes clave:**
- `--device cpu` → Usar CPU en lugar de GPU
- `--model convnext_tiny` → Modelo más pequeño (más rápido)
- `--batch_size 8` → Batch pequeño para CPU
- `--epochs 30` → Menos épocas para pruebas
- `--no_wandb` → Desactivar Wandb (reduce overhead)

### Opción 2: Configuración Python Optimizada

```python
# config/config_cpu.py
from config.config import Config, DataConfig, ModelConfig, TrainingConfig, LoggingConfig

def get_cpu_config():
    """Configuración optimizada para entrenamiento en CPU."""

    config = Config()

    # Device
    config.device = "cpu"

    # Modelo pequeño (crítico para CPU)
    config.model.name = "convnext_tiny"  # O "mobilenetv3_small_100"
    config.model.pretrained = True
    config.model.num_classes = 4

    # Training - Ajustado para CPU
    config.training.batch_size = 8  # Pequeño para CPU
    config.training.epochs = 30  # Reducido
    config.training.learning_rate = 1e-4

    # CRÍTICO: Desactivar AMP (solo funciona en GPU)
    config.training.use_amp = False

    # Optimizer
    config.training.optimizer = "adamw"
    config.training.weight_decay = 1e-5

    # Scheduler
    config.training.scheduler = "cosine"
    config.training.warmup_epochs = 3  # Reducido

    # Data - Optimizado para CPU
    config.data.num_workers = 0  # IMPORTANTE: 0 para CPU
    config.data.pin_memory = False  # No aplicable en CPU
    config.data.augmentation_level = "light"  # Menos overhead

    # Logging - Reducido para menos overhead
    config.logging.use_wandb = False
    config.logging.use_tensorboard = True
    config.logging.log_interval = 50  # Menos frecuente
    config.logging.eval_interval = 2  # Validar cada 2 epochs

    # Early stopping
    config.training.early_stopping_patience = 8

    return config
```

**Usar:**
```python
from config.config_cpu import get_cpu_config

config = get_cpu_config()
# Entrenar con este config
```

---

## 🚀 Optimizaciones Críticas para CPU

### 1. Usar Modelo Más Pequeño

```bash
# ❌ MUY LENTO en CPU
python scripts/train.py --device cpu --model convnext_base

# ✅ RECOMENDADO para CPU
python scripts/train.py --device cpu --model convnext_tiny
# O aún más rápido:
python scripts/train.py --device cpu --model mobilenetv3_small_100
```

**Opciones de modelos para CPU (ordenados por velocidad):**

| Modelo | Velocidad CPU | Accuracy Esperada | Recomendación |
|--------|---------------|-------------------|---------------|
| `mobilenetv3_small_100` | ⚡⚡⚡⚡⚡ Muy rápido | 88-92% | ✅ Mejor para CPU |
| `efficientnet_b0` | ⚡⚡⚡⚡ Rápido | 90-94% | ✅ Buen balance |
| `convnext_tiny` | ⚡⚡⚡ Medio | 92-95% | ⚠️ Aceptable |
| `convnext_small` | ⚡⚡ Lento | 94-96% | ❌ Muy lento |
| `convnext_base` | ⚡ Muy lento | 95-97% | ❌ No recomendado |

### 2. Reducir Batch Size

```python
# Para CPU, usa batch_size pequeño
config.training.batch_size = 4  # o 8 máximo
```

**Por qué:** CPU tiene menos memoria paralela que GPU.

### 3. Activar Multithreading de PyTorch

```python
import torch

# Usar todos los cores de CPU
torch.set_num_threads(8)  # Ajusta según tus cores
```

**Verificar cores disponibles:**
```bash
# Linux/Mac
nproc
# O
python -c "import os; print(os.cpu_count())"
```

### 4. num_workers = 0 (Crítico)

```python
config.data.num_workers = 0  # SIEMPRE 0 para CPU
```

**Por qué:** En CPU, múltiples workers compiten por los mismos cores.

### 5. Reducir Augmentation

```bash
python scripts/train.py --device cpu --augmentation light
```

**Por qué:** Augmentation pesado añade overhead en CPU.

### 6. Reducir Épocas Inicialmente

```bash
# Primera prueba: 10 épocas
python scripts/train.py --device cpu --epochs 10 --quick_test

# Si funciona bien, aumentar a 30-50
python scripts/train.py --device cpu --epochs 30
```

### 7. Desactivar Wandb

```bash
python scripts/train.py --device cpu --no_wandb
```

**Por qué:** Wandb añade overhead de logging.

---

## 📋 Configuración Completa Recomendada para CPU

### Script Completo: `train_cpu.py`

```python
#!/usr/bin/env python
"""
Script optimizado para entrenar en CPU sin GPU.
"""

import torch
from config.config import Config
from data.dataset import BananaDiseaseDataset
from data.augmentation import get_transforms
from training.trainer import Trainer

# Configurar threads de CPU
import os
num_cores = os.cpu_count()
torch.set_num_threads(num_cores)

print(f"Configurando para CPU con {num_cores} cores")

# Configuración optimizada para CPU
config = Config()

# Device
config.device = "cpu"

# Modelo pequeño y rápido
config.model.name = "mobilenetv3_small_100"  # O "efficientnet_b0"
config.model.pretrained = True
config.model.num_classes = 4
config.model.drop_rate = 0.2

# Training
config.training.batch_size = 8
config.training.epochs = 30
config.training.learning_rate = 1e-4
config.training.use_amp = False  # AMP solo en GPU
config.training.optimizer = "adamw"
config.training.weight_decay = 1e-5
config.training.scheduler = "cosine"
config.training.warmup_epochs = 3
config.training.early_stopping_patience = 8

# Data
config.data.data_dir = "./data"
config.data.train_dir = "train"
config.data.val_dir = "val"
config.data.test_dir = "test"
config.data.classes = ["cordana", "healthy", "pestalotiopsis", "sigatoka"]
config.data.image_size = (224, 224)
config.data.num_workers = 0  # CRÍTICO para CPU
config.data.pin_memory = False
config.data.augmentation_level = "light"

# Logging
config.logging.use_wandb = False
config.logging.use_tensorboard = True
config.logging.log_interval = 50
config.logging.eval_interval = 2  # Cada 2 epochs
config.logging.verbose = True

print("\n" + "="*70)
print("CONFIGURACIÓN DE ENTRENAMIENTO EN CPU")
print("="*70)
print(f"\nDevice: {config.device}")
print(f"CPU cores: {num_cores}")
print(f"Modelo: {config.model.name}")
print(f"Batch size: {config.training.batch_size}")
print(f"Epochs: {config.training.epochs}")
print(f"Augmentation: {config.data.augmentation_level}")
print(f"Mixed precision (AMP): {config.training.use_amp}")
print("\n⚠️  Advertencia: CPU es ~10-20x más lento que GPU")
print("   Tiempo estimado: 3-4 horas (30 epochs)")
print("="*70 + "\n")

# Crear datasets
print("[INFO] Cargando datasets...")
train_dataset = BananaDiseaseDataset(
    root_dir=f"{config.data.data_dir}/{config.data.train_dir}",
    transform=get_transforms("train", config.data.image_size, config.data.augmentation_level),
    classes=config.data.classes
)

val_dataset = BananaDiseaseDataset(
    root_dir=f"{config.data.data_dir}/{config.data.val_dir}",
    transform=get_transforms("val", config.data.image_size),
    classes=config.data.classes
)

print(f"✅ Train: {len(train_dataset)} imágenes")
print(f"✅ Val: {len(val_dataset)} imágenes")

# Entrenar
print("\n[INFO] Iniciando entrenamiento...")
trainer = Trainer(config)
trainer.train(train_dataset, val_dataset)

print("\n✅ Entrenamiento completado!")
```

**Ejecutar:**
```bash
python train_cpu.py
```

---

## ⏱️ Estimación de Tiempos

### Con `mobilenetv3_small_100` (Recomendado)

| Epochs | CPU 4 cores | CPU 8 cores | CPU 16 cores |
|--------|-------------|-------------|--------------|
| 10 | 1 hora | 45 min | 30 min |
| 30 | 3 horas | 2 horas | 1.5 horas |
| 50 | 5 horas | 3.5 horas | 2.5 horas |

### Con `convnext_tiny`

| Epochs | CPU 4 cores | CPU 8 cores | CPU 16 cores |
|--------|-------------|-------------|--------------|
| 10 | 2 horas | 1.5 horas | 1 hora |
| 30 | 6 horas | 4 horas | 3 horas |
| 50 | 10 horas | 7 horas | 5 horas |

---

## 🛠️ Solución de Problemas

### Problema: Entrenamiento extremadamente lento

**Solución 1: Verificar que estás usando el modelo correcto**
```python
# ❌ NO USES en CPU
config.model.name = "convnext_base"  # Demasiado grande

# ✅ USA en CPU
config.model.name = "mobilenetv3_small_100"
```

**Solución 2: Verificar threads de PyTorch**
```python
import torch
print(f"Threads: {torch.get_num_threads()}")

# Si es 1, aumentar:
torch.set_num_threads(8)  # O número de tus cores
```

**Solución 3: Reducir overhead**
```python
config.logging.log_interval = 100  # Menos frecuente
config.logging.eval_interval = 5   # Validar cada 5 epochs
config.data.augmentation_level = "light"
```

### Problema: Out of Memory en CPU

**Solución: Reducir batch size**
```python
config.training.batch_size = 4  # De 8 a 4
# O incluso
config.training.batch_size = 1
config.training.gradient_accumulation_steps = 8  # Efectivo = 8
```

### Problema: Proceso se congela

**Causa:** Probablemente `num_workers > 0` en CPU

**Solución:**
```python
config.data.num_workers = 0  # SIEMPRE 0 para CPU
```

---

## 💡 Estrategias Alternativas

### 1. Entrenar con Menos Datos

Si tu dataset es grande (>5000 imágenes), puedes entrenar con un subset:

```python
# En data/dataset.py o crear subset
import random

class SubsetDataset:
    def __init__(self, full_dataset, fraction=0.3):
        self.dataset = full_dataset
        indices = list(range(len(full_dataset)))
        random.shuffle(indices)
        self.indices = indices[:int(len(indices) * fraction)]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]

# Usar solo 30% de los datos para entrenamiento rápido
train_dataset = SubsetDataset(full_train_dataset, fraction=0.3)
```

### 2. Transfer Learning Agresivo

Congelar casi todo el modelo, entrenar solo el clasificador:

```python
from models.classifier import BananaClassifier

model = BananaClassifier(
    model_name="mobilenetv3_small_100",
    num_classes=4,
    pretrained=True
)

# Congelar TODA la red excepto el clasificador
for name, param in model.named_parameters():
    if 'classifier' not in name:  # Solo entrenar el clasificador
        param.requires_grad = False

# Ahora el entrenamiento es ~5x más rápido
```

### 3. Usar Google Colab (GPU Gratis)

Si el tiempo es crítico, considera usar Google Colab:

```bash
# 1. Subir tu código a Google Drive
# 2. Abrir Google Colab: https://colab.research.google.com
# 3. Montar Drive y usar GPU T4 gratis

# En Colab:
# Runtime > Change runtime type > GPU > T4
# Tendrás GPU gratis por ~12 horas/día
```

**Template para Colab:**
```python
# Colab notebook
!git clone https://github.com/tu-usuario/banana-disease-classifier.git
%cd banana-disease-classifier

# Instalar dependencias
!pip install -r requirements.txt

# Verificar GPU
import torch
print(f"CUDA disponible: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")

# Entrenar
!python scripts/train.py --data_dir ./data/train --device cuda
```

---

## 📊 Comparación Final: CPU vs GPU

| Aspecto | CPU | GPU (RTX 4060) | GPU (M4) |
|---------|-----|----------------|----------|
| **Costo** | $0 (ya tienes) | ~$300 | ~$1500 (Mac) |
| **Velocidad** | 100% (base) | **2000%** (20x) | **1800%** (18x) |
| **Tiempo (30 ep)** | 3-6 horas | 20-30 min | 25-35 min |
| **Energía** | ~50W | ~115W | ~20W |
| **Accuracy** | Igual | Igual | Igual |
| **Conveniencia** | ✅ Disponible ya | ⚠️ Comprar GPU | ⚠️ Comprar Mac |

---

## ✅ Checklist para CPU

Antes de entrenar:
- [ ] `config.device = "cpu"`
- [ ] `config.training.use_amp = False`
- [ ] `config.data.num_workers = 0`
- [ ] `config.data.pin_memory = False`
- [ ] Modelo pequeño: `mobilenetv3_small_100` o `efficientnet_b0`
- [ ] Batch size pequeño: 4-8
- [ ] Augmentation light
- [ ] `torch.set_num_threads(N)` con N = cores de tu CPU

Durante entrenamiento:
- [ ] Monitor CPU usage: `top` o Task Manager
- [ ] Todas las cores activas (>80% uso)
- [ ] Sin swap excesivo (< 1GB swap usado)

Optimizaciones:
- [ ] Wandb desactivado (`--no_wandb`)
- [ ] Logging reducido (`log_interval = 50-100`)
- [ ] Validación menos frecuente (`eval_interval = 2`)

---

## 🎯 Recomendación Final

### Si tienes CPU:

1. **Para experimentación rápida:**
   ```bash
   python scripts/train.py \
       --device cpu \
       --model mobilenetv3_small_100 \
       --batch_size 8 \
       --epochs 10 \
       --quick_test \
       --no_wandb
   ```
   Tiempo: ~30-60 min

2. **Para entrenamiento completo:**
   ```bash
   python train_cpu.py  # Script optimizado arriba
   ```
   Tiempo: ~3-4 horas (30 epochs)

3. **Para máxima precisión:**
   - Considera Google Colab (GPU T4 gratis)
   - O rentar GPU en cloud (AWS, Lambda Labs, etc.)

---

## 📚 Recursos

- **Documentación general**: [CLAUDE.md](CLAUDE.md)
- **Si consigues GPU NVIDIA**: [QUICK_START_OPTIMIZATION.md](QUICK_START_OPTIMIZATION.md)
- **Si consigues Mac**: [GUIA_APPLE_SILICON.md](GUIA_APPLE_SILICON.md)

---

**CPU es 10-20x más lento, pero FUNCIONA.** Si no tienes GPU, puedes entrenar exitosamente siguiendo esta guía. La accuracy será idéntica, solo tomará más tiempo. ⏱️💻
