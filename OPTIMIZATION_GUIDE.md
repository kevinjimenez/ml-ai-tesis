# Guía de Optimización para Mejores Resultados

Esta guía te ayudará a maximizar la precisión y rendimiento del clasificador de enfermedades de banano.

## 📊 1. Optimización del Dataset (Impacto: ⭐⭐⭐⭐⭐)

### Calidad de Datos

**Mínimos Recomendados por Clase:**
- ✅ **Óptimo**: 1000+ imágenes por clase
- ⚠️ **Aceptable**: 500-1000 imágenes por clase
- ❌ **Insuficiente**: <500 imágenes por clase

**Verificar Distribución:**
```bash
python verify_dataset.py --data_dir ./data/train
```

**Si tu dataset está desbalanceado:**
```python
# El sistema aplica automáticamente class weights
# Pero puedes aumentar manualmente las clases minoritarias con:

# 1. Más augmentation para clases minoritarias
config.data.augmentation_level = "heavy"  # Para clases con <500 imgs

# 2. Verificar que class weights están activos
# En scripts/train.py línea 318-321 (ya está implementado)
```

### Calidad de Imágenes

**Checklist de Calidad:**
- [ ] Imágenes nítidas (no borrosas)
- [ ] Buena iluminación (evitar sub/sobre exposición)
- [ ] Hoja ocupa >50% del frame
- [ ] Fondo no distrae (preferible fondo uniforme)
- [ ] Diferentes ángulos y condiciones de luz
- [ ] Sin marcas de agua o texto superpuesto

**Limpieza de Dataset:**
```bash
# Detectar imágenes corruptas o duplicadas
python -c "
from pathlib import Path
from PIL import Image
import hashlib

data_dir = Path('./data/train')
hashes = {}
corrupted = []

for img_path in data_dir.rglob('*.jpg'):
    try:
        # Verificar que se puede abrir
        img = Image.open(img_path)
        img.verify()

        # Detectar duplicados
        with open(img_path, 'rb') as f:
            file_hash = hashlib.md5(f.read()).hexdigest()
        if file_hash in hashes:
            print(f'Duplicado: {img_path} == {hashes[file_hash]}')
        hashes[file_hash] = img_path
    except Exception as e:
        print(f'Corrupta: {img_path} - {e}')
        corrupted.append(img_path)

print(f'\nTotal imágenes corruptas: {len(corrupted)}')
"
```

## 🧠 2. Selección de Modelo Óptimo (Impacto: ⭐⭐⭐⭐)

### Matriz de Decisión

| Tamaño Dataset | Modelo Recomendado | Batch Size | Epochs | Expected Acc |
|----------------|-------------------|------------|--------|--------------|
| <500 imgs/clase | `convnext_tiny` | 32 | 30-50 | 85-90% |
| 500-1000 imgs/clase | `convnext_small` | 32 | 50-75 | 90-93% |
| 1000-2000 imgs/clase | `convnext_base` | 32 | 50-100 | 93-96% |
| >2000 imgs/clase | `convnext_large` | 16 | 75-150 | 96-98% |

### Experimentar con Múltiples Arquitecturas

```bash
# Entrenar con diferentes modelos y comparar
python scripts/train.py --data_dir ./data/train --model convnext_base --experiment_name exp_convnext_base
python scripts/train.py --data_dir ./data/train --model efficientnetv2_m --experiment_name exp_efficientnet
python scripts/train.py --data_dir ./data/train --model swin_base_patch4_window7_224 --experiment_name exp_swin

# Comparar resultados en Wandb o revisa checkpoints/
```

## ⚙️ 3. Hiperparámetros Óptimos (Impacto: ⭐⭐⭐⭐)

### Learning Rate

**Encontrar el óptimo con Learning Rate Finder:**

```python
# Agregar a scripts/train.py antes del entrenamiento
import matplotlib.pyplot as plt
import numpy as np

def find_lr(model, train_loader, criterion, device):
    """Learning rate finder."""
    lrs = []
    losses = []

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-7)

    for i, (images, labels) in enumerate(train_loader):
        if i > 100:  # Solo 100 batches
            break

        images, labels = images.to(device), labels.to(device)

        # Forward
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Log
        lrs.append(optimizer.param_groups[0]['lr'])
        losses.append(loss.item())

        # Aumentar lr exponencialmente
        optimizer.param_groups[0]['lr'] *= 1.1

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(lrs, losses)
    plt.xscale('log')
    plt.xlabel('Learning Rate')
    plt.ylabel('Loss')
    plt.title('Learning Rate Finder')
    plt.savefig('lr_finder.png')
    print("Óptimo LR: busca donde la pérdida desciende más rápido")

# Usar: find_lr(model, train_loader, criterion, device)
```

**Reglas generales:**
- **Dataset pequeño** (<1000 imgs): lr = 5e-5
- **Dataset mediano** (1k-3k imgs): lr = 1e-4 (default)
- **Dataset grande** (>3k imgs): lr = 3e-4

### Configuración Recomendada por Escenario

**Escenario 1: Dataset Pequeño + Tiempo Limitado**
```python
config = Config()
config.model.name = "convnext_tiny"
config.training.epochs = 30
config.training.batch_size = 32
config.training.learning_rate = 5e-5
config.data.augmentation_level = "heavy"
config.training.early_stopping_patience = 8
config.training.use_mixup = True
config.training.use_cutmix = True
```

**Escenario 2: Dataset Mediano + Producción**
```python
config = Config()
config.model.name = "convnext_base"
config.training.epochs = 75
config.training.batch_size = 32
config.training.learning_rate = 1e-4
config.data.augmentation_level = "medium"
config.training.early_stopping_patience = 12
config.training.scheduler = "cosine"
config.training.warmup_epochs = 5
```

**Escenario 3: Dataset Grande + Máxima Precisión**
```python
config = Config()
config.model.name = "convnext_large"
config.training.epochs = 100
config.training.batch_size = 16
config.training.gradient_accumulation_steps = 2  # Effective batch = 32
config.training.learning_rate = 8e-5
config.data.augmentation_level = "medium"
config.training.early_stopping_patience = 15
config.training.label_smoothing = 0.1
config.training.use_mixup = True
config.training.mixup_alpha = 0.3
```

## 🔄 4. Data Augmentation Óptimo (Impacto: ⭐⭐⭐⭐)

### Nivel según Dataset

```bash
# Dataset >3000 imágenes - augmentation ligero
python scripts/train.py --data_dir ./data/train --augmentation light

# Dataset 1000-3000 - augmentation medio (RECOMENDADO)
python scripts/train.py --data_dir ./data/train --augmentation medium

# Dataset <1000 - augmentation pesado
python scripts/train.py --data_dir ./data/train --augmentation heavy
```

### Augmentation Personalizado

Si necesitas control fino, modifica `data/augmentation.py`:

```python
# Para agricultura específicamente, útil agregar:

# 1. Variaciones de brillo/contraste (diferentes horas del día)
A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7)

# 2. Sombras (hojas bajo árboles)
A.RandomShadow(shadow_roi=(0, 0.5, 1, 1), num_shadows_lower=1, num_shadows_upper=3, p=0.4)

# 3. Efectos climáticos
A.RandomRain(p=0.2)
A.RandomFog(p=0.1)

# 4. Simulación de cámara móvil
A.MotionBlur(blur_limit=7, p=0.3)
```

## 📈 5. Estrategias de Entrenamiento Avanzadas (Impacto: ⭐⭐⭐)

### Transfer Learning Progresivo

**Fase 1: Freeze Backbone (Primeras 5-10 épocas)**
```python
# En scripts/train.py después de crear el modelo (línea 305)
model.freeze_backbone()  # Solo entrena el clasificador

# Entrenar 10 épocas
trainer.train(epochs=10)

# Fase 2: Unfreeze todo
model.unfreeze_backbone()
# Reducir learning rate
optimizer.param_groups[0]['lr'] = 1e-5

# Continuar entrenamiento
trainer.train(epochs=40)  # Total 50 épocas
```

### Ensemble de Modelos

Para máxima precisión, entrena múltiples modelos y promedia:

```python
# scripts/ensemble_predict.py
import torch
from models.classifier import BananaClassifier

models = [
    BananaClassifier.load('checkpoints/convnext_base.pth'),
    BananaClassifier.load('checkpoints/efficientnet_m.pth'),
    BananaClassifier.load('checkpoints/swin_base.pth')
]

def ensemble_predict(image):
    predictions = []
    for model in models:
        model.eval()
        with torch.no_grad():
            pred = torch.softmax(model(image), dim=1)
            predictions.append(pred)

    # Promedio de predicciones
    ensemble_pred = torch.stack(predictions).mean(dim=0)
    return ensemble_pred.argmax(dim=1)

# Típicamente gana 1-3% de precisión
```

### Test-Time Augmentation (TTA)

```bash
# En evaluación, usa TTA para mejor precisión
python scripts/evaluate.py \
    --checkpoint checkpoints/best_model.pth \
    --data_dir ./data/test \
    --use_tta  # +1-2% accuracy típicamente
```

## 🔍 6. Validación y Monitoreo (Impacto: ⭐⭐⭐⭐)

### Usar Validación Estratificada

Asegurar que train/val/test tienen distribución similar:

```python
# En data/dataset.py ya está implementado create_data_splits()
from data.dataset import create_data_splits

train_dataset, val_dataset, test_dataset = create_data_splits(
    root_dir='./data/all_images',
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    random_state=42,
    stratified=True  # Mantiene proporción de clases
)
```

### Detectar Overfitting Temprano

Monitorear diferencia train/val accuracy:

```bash
# Durante entrenamiento, revisar:
# - Si val_acc se estanca pero train_acc sube → OVERFITTING

# Soluciones:
# 1. Aumentar augmentation
config.data.augmentation_level = "heavy"

# 2. Aumentar regularización
config.model.drop_rate = 0.3  # de 0.2 a 0.3
config.training.weight_decay = 5e-5  # de 1e-5 a 5e-5

# 3. Reducir capacidad del modelo
config.model.name = "convnext_small"  # En lugar de convnext_base

# 4. Early stopping más agresivo
config.training.early_stopping_patience = 8  # de 10 a 8
```

## 📊 7. Métricas y Análisis (Impacto: ⭐⭐⭐)

### Matriz de Confusión Detallada

Después de entrenar, analiza errores:

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/best_model.pth \
    --data_dir ./data/test \
    --output_dir ./analysis

# Revisar confusion_matrix.png
# Identifica qué clases se confunden más
```

### Análisis de Errores

```python
# scripts/analyze_errors.py
import torch
from PIL import Image
from pathlib import Path

def analyze_misclassifications(model, test_loader, classes):
    """Guarda imágenes mal clasificadas para análisis."""
    model.eval()
    errors_dir = Path('errors_analysis')
    errors_dir.mkdir(exist_ok=True)

    with torch.no_grad():
        for images, labels, paths in test_loader:
            outputs = model(images)
            preds = outputs.argmax(dim=1)

            # Encontrar errores
            wrong_idx = (preds != labels).nonzero(as_tuple=True)[0]

            for idx in wrong_idx:
                true_label = classes[labels[idx]]
                pred_label = classes[preds[idx]]

                # Guardar imagen con info
                img = Image.open(paths[idx])
                save_path = errors_dir / f"{true_label}_as_{pred_label}_{idx}.jpg"
                img.save(save_path)

                print(f"Error: {true_label} → {pred_label} | Conf: {outputs[idx].max():.2f}")

# Ejecutar y revisar manualmente las imágenes mal clasificadas
# Te ayudará a entender qué mejorar en el dataset
```

## 🎯 8. Checklist de Optimización Completa

### Antes de Entrenar
- [ ] Dataset tiene >500 imgs por clase
- [ ] Dataset balanceado (o class weights activos)
- [ ] Imágenes validadas (sin corruptas)
- [ ] Split train/val/test estratificado
- [ ] GPU detectada: `python check_system.py`
- [ ] Modelo apropiado para tamaño de dataset
- [ ] Learning rate apropiado (1e-4 para empezar)
- [ ] Augmentation según tamaño de dataset

### Durante Entrenamiento
- [ ] Monitorear train/val gap (detectar overfitting)
- [ ] GPU utilization >80%: `watch -n 1 nvidia-smi`
- [ ] Wandb dashboard actualizado
- [ ] Early stopping activo
- [ ] Guardar checkpoints cada 5 épocas

### Después de Entrenar
- [ ] Evaluar en test set: `scripts/evaluate.py`
- [ ] Analizar matriz de confusión
- [ ] Identificar clases problemáticas
- [ ] Probar TTA: `--use_tta`
- [ ] Si accuracy <90%, iterar mejorando dataset

## 🚀 9. Pipeline Recomendado para Máxima Precisión

```bash
# Paso 1: Verificar dataset
python verify_dataset.py --data_dir ./data/train

# Paso 2: Prueba rápida
python scripts/train.py \
    --data_dir ./data/train \
    --quick_test \
    --no_wandb

# Paso 3: Entrenamiento optimizado
python scripts/train.py \
    --data_dir ./data/train \
    --model convnext_base \
    --epochs 75 \
    --batch_size 32 \
    --lr 1e-4 \
    --augmentation medium \
    --experiment_name production_v1

# Paso 4: Evaluación con TTA
python scripts/evaluate.py \
    --checkpoint checkpoints/best_model.pth \
    --data_dir ./data/test \
    --use_tta \
    --output_dir ./results

# Paso 5: Si accuracy <objetivo, iterar:
# - Analizar matriz de confusión
# - Mejorar clases problemáticas
# - Ajustar hiperparámetros
# - Repetir desde Paso 3
```

## 📚 10. Recursos Adicionales

**Learning Rate Schedules Avanzados:**
```python
# OneCycle - convergencia más rápida
config.training.scheduler = "onecycle"
config.training.learning_rate = 3e-4
config.training.epochs = 50

# Cosine con warmup - más estable
config.training.scheduler = "cosine"
config.training.warmup_epochs = 5
config.training.min_lr = 1e-7
```

**Mixup y CutMix para Regularización:**
```python
# Ya implementado, asegurar que está activo
config.training.use_mixup = True
config.training.mixup_alpha = 0.2  # Aumentar a 0.3 para más regularización
config.training.use_cutmix = True
config.training.cutmix_alpha = 1.0
```

---

## 💡 Regla de Oro

> **El 80% de la mejora viene del dataset, no del modelo.**
>
> Antes de experimentar con hiperparámetros complejos:
> 1. Mejora la calidad de tus imágenes
> 2. Aumenta la cantidad de datos
> 3. Balancea las clases
>
> Solo entonces optimiza el modelo y entrenamiento.

---

**¿Necesitas ayuda específica con alguno de estos puntos?** Puedo ayudarte a implementar cualquiera de estas optimizaciones.
