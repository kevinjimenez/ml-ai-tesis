# 🍌 Banana Disease Classification System

Sistema profesional de clasificación de enfermedades de banano usando Deep Learning con PyTorch. Diseñado para investigación agrícola y aplicaciones de producción.

![Python](https://img.shields.io/badge/Python-3.13-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 🎯 Objetivo

Identificar automáticamente enfermedades en hojas de banano mediante visión por computadora, permitiendo diagnóstico temprano y tratamiento oportuno. El sistema alcanza 95-98% de precisión en condiciones óptimas.

## 📋 Clases de Enfermedades

- **Cordana** - Mancha foliar por Cordana (*Cordana musae*)
- **Healthy** - Hoja saludable sin síntomas
- **Pestalotiopsis** - Mancha foliar por Pestalotiopsis
- **Sigatoka** - Sigatoka negra/amarilla (*Mycosphaerella fijiensis*)
- **Fusarium T4** - (próximamente) Marchitez por Fusarium raza 4

## ✨ Características Principales

- ✅ **Transfer Learning**: Usa modelos preentrenados en ImageNet
- ✅ **Mixed Precision Training**: 2x más rápido en GPU
- ✅ **Data Augmentation**: Estrategias profesionales con Albumentations
- ✅ **Experiment Tracking**: Integración completa con Wandb
- ✅ **Interpretabilidad**: GradCAM, Integrated Gradients, Attention Maps
- ✅ **Early Stopping**: Evita overfitting automáticamente
- ✅ **Class Balancing**: Manejo automático de datasets desbalanceados
- ✅ **Reproducibilidad**: Seeds fijos y configuraciones versionadas

## 🛠️ Stack Tecnológico

| Componente | Librería | Propósito |
|------------|----------|-----------|
| Framework | **PyTorch 2.0+** | Deep Learning framework |
| Models | **timm** | 800+ arquitecturas SOTA preentrenadas |
| Augmentation | **Albumentations** | Data augmentation de alto rendimiento |
| Interpretability | **Captum** | Explicabilidad del modelo |
| Tracking | **Wandb** | Gestión de experimentos |
| Config | **Dataclasses** | Configuración tipada y validada |
| Metrics | **scikit-learn** | Evaluación y métricas |
| Visualization | **matplotlib/seaborn** | Gráficos y visualizaciones |

## 📁 Estructura del Proyecto
```
banana_disease_classifier/
├── config/                 # Configuraciones
│   ├── __init__.py
│   ├── config.py          # Configuración base
│   └── experiments/       # Configs de experimentos
│
├── data/                  # Data pipeline
│   ├── __init__.py
│   ├── dataset.py         # Dataset classes
│   ├── augmentation.py    # Augmentation policies
│   └── dataloader.py      # DataLoader utilities
│
├── models/                # Arquitecturas
│   ├── __init__.py
│   ├── registry.py        # Model registry
│   └── classifier.py      # Classifier models
│
├── training/              # Training logic
│   ├── __init__.py
│   ├── trainer.py         # Trainer class
│   ├── losses.py          # Loss functions
│   ├── metrics.py         # Metrics
│   └── callbacks.py       # Training callbacks
│
├── interpretation/        # Interpretabilidad
│   ├── __init__.py
│   ├── grad_methods.py    # Gradient-based methods
│   ├── attention_maps.py  # Attention visualization
│   └── feature_viz.py     # Feature analysis
│
├── utils/                 # Utilidades
│   ├── __init__.py
│   ├── logging.py         # Logging utilities
│   ├── visualization.py   # Plotting functions
│   └── io_utils.py        # I/O operations
│
├── scripts/               # Scripts principales
│   ├── train.py          # Entrenamiento
│   ├── evaluate.py       # Evaluación
│   ├── interpret.py      # Interpretabilidad
│   └── predict.py        # Predicción
│
├── tests/                # Unit tests
│   ├── test_data.py
│   ├── test_models.py
│   └── test_training.py
│
├── notebooks/            # Jupyter notebooks
│   └── exploration.ipynb
│
├── requirements.txt      # Dependencias
├── setup.py             # Package setup
└── .gitignore
```

## 🚀 Quick Start

### 1. Requisitos del Sistema

- **Python**: 3.10+ (desarrollado con 3.13)
- **GPU**: Recomendado NVIDIA con CUDA 11.7+ (funciona en CPU pero más lento)
- **RAM**: Mínimo 8GB (16GB recomendado)
- **Almacenamiento**: ~2GB para dependencias + espacio para dataset

### 2. Instalación

```bash
# Clonar el repositorio
git clone <repository-url>
cd banana_disease_classifier

# Crear entorno virtual
python -m venv venv

# Activar entorno virtual
source venv/bin/activate  # Linux/Mac
# o
venv\Scripts\activate     # Windows

# Instalar dependencias
pip install -r requirements.txt

# Verificar instalación
python check_system.py
```

### 3. Preparar Dataset

Organiza tus imágenes en la siguiente estructura:

```
data/
├── train/
│   ├── cordana/
│   │   ├── img001.jpg
│   │   ├── img002.jpg
│   │   └── ...
│   ├── healthy/
│   │   └── ...
│   ├── pestalotiopsis/
│   │   └── ...
│   └── sigatoka/
│       └── ...
├── val/
│   ├── cordana/
│   ├── healthy/
│   ├── pestalotiopsis/
│   └── sigatoka/
└── test/
    └── ... (misma estructura)
```

**Recomendaciones**:
- Mínimo 100 imágenes por clase (idealmente 500-1000+)
- Formato: JPG, PNG (preferiblemente JPG)
- Resolución: Cualquiera (se redimensiona automáticamente a 224x224)
- Validar dataset: `python verify_dataset.py --data_dir ./data/train`

### 4. Entrenar tu Primer Modelo

#### Prueba Rápida (2 épocas, sin Wandb)
```bash
python scripts/train.py \
    --data_dir ./data/train \
    --quick_test
```

#### Entrenamiento Completo
```bash
python scripts/train.py \
    --data_dir ./data/train \
    --model convnext_base \
    --epochs 50 \
    --batch_size 32 \
    --lr 1e-4 \
    --augmentation medium \
    --experiment_name mi_primer_experimento
```

#### Entrenamiento Avanzado con Configuración Personalizada
```bash
# Crear archivo config personalizado
cp config/config.py config/my_config.yaml

# Entrenar con config
python scripts/train.py --config config/my_config.yaml
```

**Parámetros importantes**:
- `--model`: Arquitectura (`convnext_base`, `efficientnetv2_m`, `vit_base_patch16_224`)
- `--batch_size`: Ajustar según tu GPU (32 para 8GB VRAM, 64 para 16GB+)
- `--augmentation`: Nivel de data augmentation (`light`, `medium`, `heavy`)
- `--no_wandb`: Desactivar tracking de Wandb

### 5. Evaluar el Modelo

```bash
# Evaluación básica
python scripts/evaluate.py \
    --checkpoint checkpoints/best_model.pth \
    --data_dir ./data/test \
    --batch_size 32

# Evaluación con Test-Time Augmentation (TTA)
python scripts/evaluate.py \
    --checkpoint checkpoints/best_model.pth \
    --data_dir ./data/test \
    --use_tta \
    --output_dir ./evaluation_results
```

Esto genera:
- Métricas detalladas (Accuracy, Precision, Recall, F1)
- Matriz de confusión (`confusion_matrix.png`)
- Gráficos por clase (`per_class_metrics.png`)
- Resultados en JSON (`evaluation_metrics.json`)

### 6. Interpretabilidad

```bash
python scripts/interpret.py \
    --model_path checkpoints/best_model.pth \
    --image_path samples/diseased_leaf.jpg
```

Genera visualizaciones mostrando qué regiones de la imagen influyeron en la predicción.

## 📊 Resultados Esperados

| Métrica | Valor Esperado | Condiciones |
|---------|----------------|-------------|
| **Accuracy** | 95-98% | Dataset balanceado, 1000+ imgs/clase |
| **Training Time (GPU)** | ~30 min | GPU moderna (RTX 3060+), 50 épocas |
| **Training Time (CPU)** | ~3 horas | CPU moderno, 50 épocas |
| **Inference** | <50ms/imagen | GPU, batch_size=1 |
| **Model Size** | 300-400 MB | ConvNeXt Base |

## 🔬 Modelos Disponibles

### Recomendados por Tamaño de Dataset

| Dataset Size | Modelo Recomendado | Parámetros | Velocidad | Precisión |
|--------------|-------------------|------------|-----------|-----------|
| **Pequeño** (<1K imgs) | `convnext_tiny` | 28M | ⚡⚡⚡ | ⭐⭐⭐ |
| **Mediano** (1K-5K) | `convnext_base` ✅ | 89M | ⚡⚡ | ⭐⭐⭐⭐ |
| **Grande** (>5K) | `convnext_large` | 197M | ⚡ | ⭐⭐⭐⭐⭐ |

### Todas las Arquitecturas Disponibles

<details>
<summary>Ver lista completa de modelos (Click para expandir)</summary>

**ConvNeXt** (Recomendado - Balance óptimo):
- `convnext_tiny` - 28M params
- `convnext_small` - 50M params
- `convnext_base` - 89M params ⭐ **DEFAULT**
- `convnext_large` - 197M params

**EfficientNet** (Más eficiente):
- `efficientnetv2_s` - 24M params
- `efficientnetv2_m` - 54M params
- `efficientnetv2_l` - 119M params

**Vision Transformer** (Requiere más datos):
- `vit_base_patch16_224` - 86M params
- `vit_large_patch16_224` - 307M params

**Swin Transformer** (Mejor que ViT para imágenes):
- `swin_tiny_patch4_window7_224` - 28M params
- `swin_base_patch4_window7_224` - 88M params

**ResNet** (Clásico, confiable):
- `resnet50` - 25M params
- `resnet101` - 45M params

</details>

Para listar todos los modelos disponibles:
```python
from models.classifier import ModelRegistry
ModelRegistry.list_models()
```

## 📚 Guía de Uso Avanzado

### Configuración Personalizada

Crea un archivo YAML con tu configuración:

```yaml
# config/my_experiment.yaml
data:
  classes: ["cordana", "healthy", "pestalotiopsis", "sigatoka"]
  image_size: [224, 224]
  augmentation_level: "heavy"

model:
  name: "convnext_base"
  pretrained: true
  drop_rate: 0.2

training:
  epochs: 100
  batch_size: 64
  learning_rate: 0.0001
  optimizer: "adamw"
  scheduler: "cosine"
  use_amp: true  # Mixed precision
  early_stopping_patience: 15
```

Usar la configuración:
```bash
python scripts/train.py --config config/my_experiment.yaml
```

### Fine-tuning Gradual

```python
from models.classifier import BananaClassifier
from config.config import Config

config = Config()
model = BananaClassifier(model_name='convnext_base', num_classes=4)

# Opción 1: Congelar backbone completo (solo entrenar classifier)
model.freeze_backbone()

# Opción 2: Descongelar últimas N capas
model.unfreeze_last_n_layers(n=3)

# Opción 3: Descongelar todo
model.unfreeze_backbone()
```

### Manejo de Dataset Desbalanceado

El sistema detecta automáticamente el desbalanceo y calcula pesos:

```python
from data.dataset import BananaDiseaseDataset

dataset = BananaDiseaseDataset(
    root_dir='./data/train',
    classes=["cordana", "healthy", "pestalotiopsis", "sigatoka"]
)

# Ver distribución
dataset.print_statistics()

# Obtener pesos para loss function
class_weights = dataset.get_class_weights_tensor()
# Se aplica automáticamente en train.py
```

### Experiment Tracking con Wandb

```bash
# Primer uso: Login a Wandb
wandb login

# Entrenar con tracking
python scripts/train.py \
    --data_dir ./data/train \
    --experiment_name "cordana_detection_v1" \
    --wandb_project "banana-diseases"

# Desactivar wandb
python scripts/train.py --data_dir ./data/train --no_wandb
```

Wandb registra automáticamente:
- Todas las configuraciones
- Métricas por época y por batch
- Gradientes del modelo
- Checkpoints del mejor modelo
- Visualizaciones de predicciones

### Resumir Entrenamiento Interrumpido

```python
from training.trainer import Trainer

# Cargar checkpoint
trainer = Trainer(...)
trainer.load_checkpoint('checkpoints/checkpoint_epoch_30.pth')

# Continuar entrenamiento
trainer.train(epochs=50)  # Continuará desde época 30
```

## 🧪 Testing

```bash
# Ejecutar todos los tests
pytest tests/

# Test con coverage
pytest --cov=. tests/

# Test específico
pytest tests/test_models.py -v

# Test rápido (solo funcionalidad básica)
pytest tests/ -m "not slow"
```

## 🐛 Troubleshooting

### Error: CUDA out of memory

**Solución**: Reduce el batch size
```bash
python scripts/train.py --data_dir ./data/train --batch_size 16  # En lugar de 32
```

O habilita gradient accumulation:
```python
# En config.py
training.batch_size = 16
training.gradient_accumulation_steps = 2  # Simula batch_size=32
```

### Error: ModuleNotFoundError

**Solución**: Asegúrate de activar el entorno virtual y reinstalar
```bash
source venv/bin/activate
pip install -r requirements.txt --upgrade
```

### Warning: Imbalanced dataset

**Solución**: El sistema maneja esto automáticamente, pero puedes:
1. Recolectar más imágenes de clases minoritarias
2. Usar augmentation más agresivo en clases minoritarias
3. Los class weights ya se aplican automáticamente

### Modelo no converge / Loss no baja

**Posibles causas y soluciones**:

1. **Learning rate muy alto/bajo**
   ```bash
   # Probar diferentes learning rates
   python scripts/train.py --lr 1e-3  # Más alto
   python scripts/train.py --lr 1e-5  # Más bajo
   ```

2. **Dataset muy pequeño**
   - Necesitas al menos 100 imgs/clase
   - Usa `--augmentation heavy` para aumentar variedad

3. **Modelo muy complejo para el dataset**
   ```bash
   # Usar modelo más pequeño
   python scripts/train.py --model convnext_tiny
   ```

### Wandb no funciona

**Solución**:
```bash
# Opción 1: Login
wandb login

# Opción 2: Usar offline mode
export WANDB_MODE=offline

# Opción 3: Desactivar
python scripts/train.py --no_wandb
```

## 📖 Documentación Adicional

- **CLAUDE.md**: Guía técnica detallada de la arquitectura
- **config/config.py**: Todos los parámetros configurables
- **Notebooks**: Ejemplos interactivos en `notebooks/`

## 🤝 Contribución

Para contribuir al proyecto:

1. Fork el repositorio
2. Crea una rama para tu feature (`git checkout -b feature/nueva-funcionalidad`)
3. Commit tus cambios (`git commit -am 'Agregar nueva funcionalidad'`)
4. Push a la rama (`git push origin feature/nueva-funcionalidad`)
5. Crea un Pull Request

## 📄 Licencia

Este proyecto está bajo la Licencia MIT. Ver archivo `LICENSE` para más detalles.

## 🙏 Agradecimientos

- **timm**: Ross Wightman por la increíble librería de modelos
- **PyTorch**: Por el framework de Deep Learning
- **Albumentations**: Por las herramientas de augmentation
- **Wandb**: Por el sistema de experiment tracking

## 📧 Contacto

Para preguntas, sugerencias o reportar bugs, por favor abre un issue en GitHub.

---

**Desarrollado con ❤️ para la agricultura sostenible**
