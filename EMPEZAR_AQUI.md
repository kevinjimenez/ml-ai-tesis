# 🚀 EMPEZAR AQUÍ - Guía Paso a Paso

Esta guía te llevará desde la instalación hasta entrenar tu primer modelo con los mejores resultados posibles.

---

## 📋 Paso 0: Requisitos Previos

Antes de empezar, asegúrate de tener:

- [ ] Python 3.13 instalado
- [ ] Un dataset de imágenes organizadas por carpetas (cordana, healthy, pestalotiopsis, sigatoka)
- [ ] Al menos una de estas opciones:
  - GPU NVIDIA (RTX 4060, 3060, 4070, etc.)
  - Mac con Apple Silicon (M1/M2/M3/M4)
  - CPU (funcionará, pero más lento)

---

## 🔧 Paso 1: Instalación (Primera vez solamente)

### 1.1 Crear y activar entorno virtual

```bash
# Crear entorno virtual
python -m venv venv

# Activar entorno virtual
# En Mac/Linux:
source venv/bin/activate

# En Windows:
venv\Scripts\activate
```

Deberías ver `(venv)` al inicio de tu terminal.

### 1.2 Instalar dependencias

```bash
pip install -r requirements.txt
```

**Tiempo:** 2-5 minutos

### 1.3 Verificar instalación

```bash
python check_system.py
```

**Salida esperada:**
```
✅ Todas las dependencias instaladas correctamente
PyTorch: 2.x.x
CUDA disponible: True  # o MPS disponible si es Mac
GPU: NVIDIA GeForce RTX 4060  # o tu GPU/chip
```

---

## 📁 Paso 2: Preparar tu Dataset

### 2.1 Estructura requerida

Tu dataset debe estar organizado así:

```
data/
├── train/
│   ├── cordana/
│   │   ├── imagen1.jpg
│   │   ├── imagen2.jpg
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
    ├── cordana/
    ├── healthy/
    ├── pestalotiopsis/
    └── sigatoka/
```

**⚠️ IMPORTANTE:**
- Los nombres de carpetas deben ser exactamente: `cordana`, `healthy`, `pestalotiopsis`, `sigatoka`
- Mínimo recomendado: 500 imágenes por clase en `train/`
- Formato de imágenes: `.jpg`, `.jpeg`, `.png`

### 2.2 Si no tienes train/val/test separados

Si todas tus imágenes están en una carpeta, puedes dividirlas automáticamente:

```python
# Crear archivo split_dataset.py
from data.dataset import create_data_splits

create_data_splits(
    root_dir='./data/todas_imagenes',  # Tu carpeta con todas las imágenes
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    random_state=42,
    stratified=True
)
```

```bash
python split_dataset.py
```

---

## 🔍 Paso 3: Analizar tu Dataset

**Propósito:** Detectar problemas antes de entrenar.

```bash
python scripts/analyze_dataset.py --data_dir ./data/train --output_dir ./analysis
```

**Tiempo:** 1-2 minutos

**Qué hace:**
- ✅ Detecta imágenes corruptas
- 🔍 Encuentra duplicados
- ⚖️ Analiza balance de clases
- 📊 Genera gráficos y recomendaciones

**Revisar resultados:**
```bash
# Ver recomendaciones
cat ./analysis/recommendations.txt

# Ver estadísticas
cat ./analysis/dataset_analysis.json

# Ver gráfico de distribución
open ./analysis/class_distribution.png  # Mac
# o
xdg-open ./analysis/class_distribution.png  # Linux
```

---

## 🧹 Paso 4: Limpiar Dataset (Opcional pero recomendado)

**Propósito:** Eliminar duplicados e imágenes problemáticas.

### 4.1 Primero: Dry run (solo mostrar qué haría)

```bash
python scripts/clean_dataset.py --data_dir ./data/train --dry_run
```

**Revisa** lo que va a eliminar/mover.

### 4.2 Si estás de acuerdo, ejecutar limpieza real

```bash
python scripts/clean_dataset.py --data_dir ./data/train
```

**Tiempo:** 1-2 minutos

**Qué hace:**
- 💾 Crea backup automático en `./data/train_backup`
- 🗑️ Elimina duplicados e imágenes corruptas
- 📋 Genera reporte: `./data/train_cleaning_report.json`

**⚠️ IMPORTANTE:** Si algo sale mal, tu backup está en `./data/train_backup`

---

## ⚙️ Paso 5: Generar Configuración Óptima

**Propósito:** Configuración automática según tu dataset y hardware.

```bash
python scripts/auto_config.py --data_dir ./data/train --output config_optimized.yaml
```

**Tiempo:** < 1 minuto

**Qué hace:**
- 🎯 Detecta tu GPU/CPU
- 📊 Analiza tamaño del dataset
- 🧠 Selecciona mejor modelo
- 📦 Ajusta batch size, epochs, augmentation, etc.
- 💾 Guarda configuración en `config_optimized.yaml`

### 5.1 EDITAR config_optimized.yaml según tu hardware

**Si tienes GPU NVIDIA:**
```yaml
# config_optimized.yaml
device: "cuda"  # ✅ Correcto
use_amp: true   # ✅ Correcto
```

**Si tienes Mac (Apple Silicon):**
```yaml
# config_optimized.yaml
device: "mps"   # ⚠️ Cambiar de "cuda" a "mps"
use_amp: false  # ⚠️ Cambiar de true a false
num_workers: 0  # ⚠️ Cambiar de 4 a 0
pin_memory: false  # ⚠️ Cambiar de true a false
```

**Si solo tienes CPU:**
```yaml
# config_optimized.yaml
device: "cpu"   # ⚠️ Cambiar a "cpu"
use_amp: false  # ⚠️ Cambiar a false
num_workers: 0  # ⚠️ Cambiar a 0
pin_memory: false  # ⚠️ Cambiar a false
batch_size: 8   # ⚠️ Reducir si es necesario
model:
  name: "efficientnet_b0"  # ⚠️ Usar modelo más rápido
```

---

## 🧪 Paso 6: Prueba Rápida (Opcional pero MUY recomendado)

**Propósito:** Verificar que todo funciona antes del entrenamiento completo.

```bash
python scripts/train.py \
    --config config_optimized.yaml \
    --quick_test \
    --no_wandb
```

**Tiempo:** 3-5 minutos

**Qué hace:**
- ✅ Prueba 5 epochs rápidos
- ✅ Verifica que no hay errores
- ✅ Muestra velocidad de entrenamiento

**Si sale error aquí, NO continúes al Paso 7. Revisa el error y arréglalo.**

---

## 🚀 Paso 7: Entrenamiento Completo

**Propósito:** Entrenar el modelo completo con configuración óptima.

### Opción A: Con GPU NVIDIA

```bash
python scripts/train.py --config config_optimized.yaml --experiment_name mi_experimento
```

**Tiempo estimado:** 35-45 min (50 epochs, RTX 4060)

### Opción B: Con Mac (Apple Silicon)

```bash
python scripts/train.py \
    --device mps \
    --batch_size 32 \
    --model convnext_base \
    --data_dir ./data/train \
    --epochs 50 \
    --no_amp \
    --experiment_name mi_experimento_mac
```

**Tiempo estimado:** 40-50 min (M4), 50-70 min (M2), 60-90 min (M1)

### Opción C: Con CPU (sin GPU)

```bash
python scripts/train.py \
    --device cpu \
    --model efficientnet_b0 \
    --batch_size 8 \
    --data_dir ./data/train \
    --epochs 30 \
    --no_amp \
    --no_wandb \
    --experiment_name mi_experimento_cpu
```

**Tiempo estimado:** 3-4 horas (30 epochs, 8 cores)

### Monitorear progreso

Durante el entrenamiento verás:

```
Epoch 1/50: 100%|████████| 77/77 [01:23<00:00]
  • Train Loss: 1.2543 | Train Acc: 67.3%
  • Val Loss: 0.9821 | Val Acc: 73.5%
  • LR: 1.00e-05

Epoch 10/50: 100%|████████| 77/77 [01:21<00:00]
  • Train Loss: 0.3214 | Train Acc: 89.8%
  • Val Loss: 0.2987 | Val Acc: 91.2%
  ✅ Nuevo mejor modelo guardado!
```

**⚠️ Si ves "CUDA Out of Memory" o "MPS Out of Memory":**
```bash
# Reducir batch size y reintentar
python scripts/train.py --config config_optimized.yaml --batch_size 16
```

---

## 📊 Paso 8: Evaluar Resultados

**Propósito:** Medir precisión final en conjunto de test.

```bash
python scripts/evaluate.py \
    --checkpoint ./checkpoints/best_model.pth \
    --data_dir ./data/test \
    --use_tta \
    --output_dir ./evaluation
```

**Tiempo:** 2-5 minutos

**Salida:**
```
Test Accuracy: 95.3%

Classification Report:
                precision    recall  f1-score   support
    cordana       0.94      0.96      0.95       130
    healthy       0.98      0.97      0.97       160
pestalotiopsis    0.93      0.92      0.92       104
   sigatoka       0.95      0.94      0.95        96
```

**Archivos generados:**
- `./evaluation/confusion_matrix.png` - Matriz de confusión
- `./evaluation/metrics.json` - Métricas detalladas

---

## 🎯 Paso 9 (Opcional): Ensemble para +1-3% Accuracy

**Propósito:** Combinar múltiples modelos para máxima precisión.

### 9.1 Entrenar 2-3 modelos adicionales

```bash
# Modelo 2: EfficientNet
python scripts/train.py \
    --config config_optimized.yaml \
    --model efficientnetv2_m \
    --experiment_name ensemble_efficientnet

# Modelo 3: Swin Transformer
python scripts/train.py \
    --config config_optimized.yaml \
    --model swin_base_patch4_window7_224 \
    --experiment_name ensemble_swin
```

### 9.2 Combinar con Ensemble

```bash
python scripts/ensemble_predict.py \
    --checkpoints \
        ./checkpoints/mi_experimento/best_model.pth \
        ./checkpoints/ensemble_efficientnet/best_model.pth \
        ./checkpoints/ensemble_swin/best_model.pth \
    --data_dir ./data/test \
    --method average \
    --output ensemble_results.json
```

**Salida esperada:**
```
Modelo 1: 95.31%
Modelo 2: 94.90%
Modelo 3: 95.51%

Promedio individual: 95.24%
Ensemble: 96.73%
Mejora: +1.49% ✅
```

---

## ✅ Checklist de Éxito

Después de completar todos los pasos:

- [ ] ✅ Paso 1: Dependencias instaladas
- [ ] ✅ Paso 2: Dataset organizado correctamente
- [ ] ✅ Paso 3: Dataset analizado, recomendaciones revisadas
- [ ] ✅ Paso 4: Dataset limpiado (duplicados eliminados)
- [ ] ✅ Paso 5: Config optimizada generada
- [ ] ✅ Paso 6: Quick test exitoso
- [ ] ✅ Paso 7: Modelo entrenado completamente
- [ ] ✅ Paso 8: Resultados evaluados
- [ ] ✅ (Opcional) Paso 9: Ensemble creado

**Accuracy esperada:**
- Dataset pequeño (<500 imgs/clase): 85-90%
- Dataset mediano (500-2000 imgs/clase): 90-95%
- Dataset grande (>2000 imgs/clase): 95-98%

---

## 🚨 Solución de Problemas Comunes

### Error: "CUDA out of memory"

**Solución:**
```bash
python scripts/train.py --config config_optimized.yaml --batch_size 16
```

### Error: "MPS not available" (Mac)

**Solución:**
```bash
# Actualizar PyTorch
pip install --upgrade torch torchvision torchaudio

# Verificar macOS >= 12.3
sw_vers
```

### Error: "No module named 'config'"

**Solución:**
```bash
# Asegúrate de estar en el directorio correcto
cd /ruta/a/banana_disease_classifier

# Y el venv activado
source venv/bin/activate
```

### Entrenamiento muy lento

**Si tienes GPU/Mac pero va lento como CPU:**
```bash
# Verificar que detecta GPU
python check_system.py

# Debe mostrar:
# CUDA disponible: True (NVIDIA)
# o
# MPS disponible: True (Mac)
```

### Accuracy muy bajo (<80%)

**Posibles causas:**
1. Dataset muy pequeño → Necesitas más datos
2. Dataset de mala calidad → Revisa `./analysis/recommendations.txt`
3. Dataset desbalanceado → El sistema compensa automáticamente
4. Pocas épocas → Aumenta `--epochs 75`

---

## 📚 Siguientes Pasos

Después de completar esta guía:

1. **Si accuracy es suficiente (>90%):**
   - ✅ Tu modelo está listo para usar
   - Exporta el modelo para producción
   - Documenta tus resultados

2. **Si quieres mejorar más:**
   - Lee [OPTIMIZATION_GUIDE.md](OPTIMIZATION_GUIDE.md) para técnicas avanzadas
   - Prueba diferentes augmentation levels
   - Entrena ensemble de modelos
   - Aumenta el tamaño del dataset

3. **Si quieres entender más:**
   - Lee [CLAUDE.md](CLAUDE.md) para documentación técnica completa
   - Explora el código en `models/`, `training/`, `data/`

---

## 🆘 Ayuda Adicional

### Guías por Hardware:
- **GPU NVIDIA**: [QUICK_START_OPTIMIZATION.md](QUICK_START_OPTIMIZATION.md)
- **Mac M1/M2/M3/M4**: [GUIA_APPLE_SILICON.md](GUIA_APPLE_SILICON.md)
- **CPU (sin GPU)**: [GUIA_CPU.md](GUIA_CPU.md)

### Herramientas:
- **Análisis de dataset**: [scripts/analyze_dataset.py](scripts/analyze_dataset.py)
- **Limpieza**: [scripts/clean_dataset.py](scripts/clean_dataset.py)
- **Auto-config**: [scripts/auto_config.py](scripts/auto_config.py)
- **Comparar experimentos**: [scripts/compare_experiments.py](scripts/compare_experiments.py)
- **Ensemble**: [scripts/ensemble_predict.py](scripts/ensemble_predict.py)

---

## 🎉 ¡Felicidades!

Si llegaste hasta aquí, has:
- ✅ Instalado todo correctamente
- ✅ Preparado y limpiado tu dataset
- ✅ Generado configuración óptima
- ✅ Entrenado tu modelo
- ✅ Evaluado resultados

**Tu clasificador de enfermedades de banano está listo!** 🍌🎯

---

**¿Dudas?** Revisa la documentación relevante para tu caso específico en las guías enlazadas arriba.
