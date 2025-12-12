# Guía Rápida de Optimización

Esta guía te llevará paso a paso para obtener los mejores resultados posibles con tu clasificador de enfermedades de banano.

## 🎯 Flujo de Trabajo Optimizado

```
1. Analizar Dataset → 2. Generar Config Óptima → 3. Entrenar → 4. Ensemble
```

---

## Paso 1: Analizar tu Dataset

**Propósito**: Verificar calidad de imágenes, detectar duplicados, analizar balance de clases.

```bash
python scripts/analyze_dataset.py --data_dir ./data/train --output_dir ./analysis
```

**Qué hace**:
- ✅ Detecta imágenes corruptas o con problemas
- 🔍 Encuentra duplicados usando MD5 hash
- 📊 Analiza distribución de clases (desbalance)
- 💡 Genera recomendaciones específicas
- 📈 Crea visualizaciones (distribución, calidad)

**Salidas**:
```
./analysis/
├── dataset_analysis.json          # Estadísticas completas
├── class_distribution.png         # Gráfico de barras
├── recommendations.txt            # Recomendaciones específicas
└── duplicates.txt                 # Lista de duplicados (si hay)
```

**Ejemplo de salida**:
```
═══════════════════════════════════════════════════════════════════
ANÁLISIS DEL DATASET
═══════════════════════════════════════════════════════════════════

Total de imágenes: 2,450
Clases encontradas: 4

Distribución por clase:
  • cordana: 650 imágenes (26.5%)
  • healthy: 800 imágenes (32.7%)
  • pestalotiopsis: 520 imágenes (21.2%)
  • sigatoka: 480 imágenes (19.6%)

⚠️ DATASET DESBALANCEADO
  Ratio min/max: 0.60 (umbral: 0.80)
  Clase mayoritaria: healthy (800)
  Clase minoritaria: sigatoka (480)

Calidad de imágenes:
  ✅ Válidas: 2,442 (99.7%)
  ❌ Corruptas: 3 (0.1%)
  ⚠️ Muy oscuras: 15 (0.6%)
  ⚠️ Muy brillantes: 8 (0.3%)
  ⚠️ Bajo contraste: 12 (0.5%)

🔍 Duplicados encontrados: 5 pares
```

**Recomendaciones según resultados**:

- **Si < 500 imgs/clase**: Necesitas más datos o augmentation pesado
- **Si dataset desbalanceado**: Class weights (ya implementado automáticamente)
- **Si muchas corruptas (>2%)**: Limpiar dataset antes de entrenar
- **Si duplicados**: Eliminar para evitar data leakage

---

## Paso 2: Generar Configuración Óptima

**Propósito**: Crear configuración automáticamente optimizada para tu dataset y GPU.

```bash
python scripts/auto_config.py \
    --data_dir ./data/train \
    --output config_optimized.yaml
```

**Qué hace**:
- 🔍 Analiza tamaño del dataset
- 🎮 Detecta memoria de GPU disponible
- 🧠 Selecciona modelo óptimo (tiny/small/base/large)
- 📦 Ajusta batch size según VRAM
- 🔄 Configura augmentation level (light/medium/heavy)
- ⚡ Optimiza hiperparámetros (lr, epochs, etc.)

**Ejemplo de salida**:
```
═══════════════════════════════════════════════════════════════════
AUTO-CONFIGURACIÓN ÓPTIMA
═══════════════════════════════════════════════════════════════════

📊 Dataset detectado:
   Total imágenes: 2,450
   Promedio por clase: 612 imgs
   Clases: 4

🎮 GPU detectada:
   Nombre: NVIDIA GeForce RTX 4060
   VRAM: 8.0 GB

🧠 Configuración generada:

MODELO:
  • Arquitectura: convnext_base
  • Pretrained: True
  • Dropout: 0.2

ENTRENAMIENTO:
  • Épocas: 50
  • Batch size: 32
  • Learning rate: 1e-4
  • Optimizer: adamw
  • Scheduler: cosine con warmup (5 épocas)
  • Mixed precision (AMP): True ✅
  • Early stopping patience: 10

DATOS:
  • Augmentation level: medium
  • Num workers: 4
  • Pin memory: True

💡 JUSTIFICACIÓN:
  ✅ Dataset mediano (500-1000 imgs/clase) → convnext_base + medium augmentation
  ✅ GPU 8GB VRAM → batch_size=32 óptimo con AMP
  ✅ 50 épocas suficientes para convergencia

✅ Configuración guardada en: config_optimized.yaml
```

**Reglas de selección automática**:

| Imágenes/Clase | Modelo | Batch Size | Augmentation | Épocas |
|----------------|--------|------------|--------------|--------|
| < 500 | `convnext_tiny` | 64 | heavy | 30 |
| 500-1000 | `convnext_base` | 32 | medium | 50 |
| 1000-2000 | `convnext_base` | 32 | medium | 75 |
| > 2000 | `convnext_large` | 16 | light | 100 |

---

## Paso 3: Entrenar con Configuración Óptima

**Opción A: Usar config YAML generada**
```bash
python scripts/train.py --config config_optimized.yaml
```

**Opción B: Usar config Python directa (RTX 4060)**
```bash
python scripts/train.py \
    --data_dir ./data/train \
    --model convnext_base \
    --batch_size 32 \
    --epochs 50 \
    --lr 1e-4 \
    --augmentation medium \
    --experiment_name optimized_v1
```

**Monitorear entrenamiento**:
```bash
# Opción 1: Wandb (recomendado)
# Abre el link que aparece en consola

# Opción 2: TensorBoard
tensorboard --logdir ./logs

# Opción 3: Monitorear GPU
watch -n 1 nvidia-smi
```

**Qué esperar**:
```
Epoch 1/50: 100%|████████| 77/77 [01:23<00:00]
  • Train Loss: 1.2543 | Train Acc: 67.3%
  • Val Loss: 0.9821 | Val Acc: 73.5%
  • LR: 1.00e-05

Epoch 10/50: 100%|████████| 77/77 [01:21<00:00]
  • Train Loss: 0.3214 | Train Acc: 89.8%
  • Val Loss: 0.2987 | Val Acc: 91.2%
  • LR: 1.00e-04
  ✅ Nuevo mejor modelo guardado!

Epoch 50/50: 100%|████████| 77/77 [01:22<00:00]
  • Train Loss: 0.0821 | Train Acc: 97.2%
  • Val Loss: 0.1543 | Val Acc: 94.8%
  • LR: 1.00e-07

🎯 Entrenamiento completado!
   Mejor Val Acc: 94.8% (epoch 48)
   Checkpoint: ./checkpoints/best_model.pth
```

---

## Paso 4: Evaluación Completa

```bash
python scripts/evaluate.py \
    --checkpoint ./checkpoints/best_model.pth \
    --data_dir ./data/test \
    --output_dir ./evaluation \
    --use_tta
```

**Qué hace**:
- ✅ Evalúa en conjunto de test
- 📊 Genera matriz de confusión
- 📈 Classification report (precision, recall, F1)
- 🔄 Test-Time Augmentation (TTA) para mejor accuracy (+1-2%)
- 💾 Guarda todas las métricas

**Salida**:
```
═══════════════════════════════════════════════════════════════════
EVALUACIÓN FINAL
═══════════════════════════════════════════════════════════════════

Test Accuracy: 95.3%

Classification Report:
                    precision    recall  f1-score   support

         cordana       0.94      0.96      0.95       130
         healthy       0.98      0.97      0.97       160
  pestalotiopsis       0.93      0.92      0.92       104
        sigatoka       0.95      0.94      0.95        96

        accuracy                           0.95       490
       macro avg       0.95      0.95      0.95       490
    weighted avg       0.95      0.95      0.95       490

✅ Resultados guardados en: ./evaluation/
```

---

## Paso 5 (Opcional): Ensemble para Máxima Precisión

**Propósito**: Combinar múltiples modelos para ganar 1-3% accuracy adicional.

### 5.1. Entrenar múltiples modelos

```bash
# Modelo 1: ConvNeXt Base
python scripts/train.py \
    --data_dir ./data/train \
    --model convnext_base \
    --experiment_name ensemble_convnext

# Modelo 2: EfficientNet
python scripts/train.py \
    --data_dir ./data/train \
    --model efficientnetv2_m \
    --experiment_name ensemble_efficientnet

# Modelo 3: Swin Transformer
python scripts/train.py \
    --data_dir ./data/train \
    --model swin_base_patch4_window7_224 \
    --experiment_name ensemble_swin
```

### 5.2. Combinar con Ensemble

```bash
python scripts/ensemble_predict.py \
    --checkpoints \
        ./checkpoints/ensemble_convnext/best_model.pth \
        ./checkpoints/ensemble_efficientnet/best_model.pth \
        ./checkpoints/ensemble_swin/best_model.pth \
    --data_dir ./data/test \
    --method average \
    --output ensemble_results.json
```

**Métodos de ensemble**:
- `average`: Promedio de probabilidades (recomendado)
- `voting`: Voto mayoritario (más robusto)

**Salida esperada**:
```
═══════════════════════════════════════════════════════════════════
ENSEMBLE PREDICTION
═══════════════════════════════════════════════════════════════════

Modelos: 3
  1. ./checkpoints/ensemble_convnext/best_model.pth
  2. ./checkpoints/ensemble_efficientnet/best_model.pth
  3. ./checkpoints/ensemble_swin/best_model.pth

Método: average
Device: cuda

[INFO] Cargando modelos...
✅ 3 modelos cargados
   Clases: ['cordana', 'healthy', 'pestalotiopsis', 'sigatoka']

[INFO] Dataset: 490 imágenes

Ensemble prediction: 100%|████████| 16/16 [00:45<00:00]

═══════════════════════════════════════════════════════════════════
RESULTADOS DEL ENSEMBLE
═══════════════════════════════════════════════════════════════════

Accuracy: 0.9673 (96.73%)

                    precision    recall  f1-score   support

         cordana       0.96      0.97      0.97       130
         healthy       0.99      0.98      0.98       160
  pestalotiopsis       0.95      0.94      0.95       104
        sigatoka       0.96      0.97      0.97        96

        accuracy                           0.97       490

═══════════════════════════════════════════════════════════════════
COMPARACIÓN CON MODELOS INDIVIDUALES
═══════════════════════════════════════════════════════════════════

Modelo 1: 0.9531 (95.31%)
Modelo 2: 0.9490 (94.90%)
Modelo 3: 0.9551 (95.51%)

Promedio individual: 0.9524 (95.24%)
Ensemble: 0.9673 (96.73%)
Mejora: +0.0149 (+1.49%)

✅ Resultados guardados en: ensemble_results.json
✅ Predicciones guardadas en: ensemble_results_predictions.npy
```

---

## 📋 Checklist Completo de Optimización

### Antes de Entrenar
- [ ] Ejecutar `analyze_dataset.py` y revisar recomendaciones
- [ ] Eliminar imágenes corruptas si hay >2%
- [ ] Eliminar duplicados detectados
- [ ] Si <500 imgs/clase, considerar recolectar más datos
- [ ] Ejecutar `auto_config.py` para generar config óptima
- [ ] Verificar GPU: `python check_system.py`
- [ ] Verificar estructura de carpetas:
  ```
  data/
  ├── train/
  │   ├── cordana/
  │   ├── healthy/
  │   ├── pestalotiopsis/
  │   └── sigatoka/
  ├── val/
  └── test/
  ```

### Durante Entrenamiento
- [ ] Monitorear GPU utilization (debe estar >80%)
- [ ] Revisar train/val gap en Wandb/TensorBoard
- [ ] Si overfitting (val loss sube, train loss baja):
  - [ ] Aumentar augmentation a "heavy"
  - [ ] Aumentar dropout (0.2 → 0.3)
  - [ ] Reducir modelo (base → small)
- [ ] Si underfitting (ambos loss altos):
  - [ ] Aumentar modelo (small → base)
  - [ ] Reducir augmentation
  - [ ] Aumentar epochs

### Después de Entrenar
- [ ] Evaluar en test set con TTA
- [ ] Analizar matriz de confusión
- [ ] Identificar clases más confundidas
- [ ] Si accuracy <90%, iterar:
  1. Mejorar dataset (más/mejor calidad)
  2. Ajustar augmentation
  3. Probar diferentes modelos
  4. Usar ensemble

### Para Producción
- [ ] Entrenar 3+ modelos diferentes
- [ ] Crear ensemble con `ensemble_predict.py`
- [ ] Validar en datos reales de campo
- [ ] Documentar threshold de confianza mínimo
- [ ] Crear pipeline de inferencia

---

## 🎯 Metas de Accuracy según Dataset

| Tamaño Dataset | Accuracy Esperada | Estrategia |
|----------------|-------------------|------------|
| <500 imgs/clase | 85-90% | Heavy augmentation, ensemble obligatorio |
| 500-1000 imgs/clase | 90-93% | Medium augmentation, modelo base |
| 1000-2000 imgs/clase | 93-96% | Medium augmentation, modelo base/large |
| >2000 imgs/clase | 96-98% | Light augmentation, ensemble para 98%+ |

---

## ⚡ Solución Rápida a Problemas Comunes

### CUDA Out of Memory
```bash
# Solución 1: Reducir batch size
--batch_size 16  # En lugar de 32

# Solución 2: Gradient accumulation (efectivo = 32)
--batch_size 16 --gradient_accumulation_steps 2

# Solución 3: Modelo más pequeño
--model convnext_small  # En lugar de convnext_base
```

### Entrenamiento muy lento
```bash
# 1. Verificar que AMP está activado
# En config debe tener: use_amp: True

# 2. Aumentar workers (si CPU es rápido)
--num_workers 8  # De 4 a 8

# 3. Verificar GPU utilization
watch -n 1 nvidia-smi
# Si <80%, el cuello de botella es CPU (aumentar workers)
```

### Overfitting evidente
```bash
# Aumentar regularización
--augmentation heavy
--dropout 0.3  # Aumentar
--mixup True   # Activar
```

### No mejora después de N epochs
```bash
# Learning rate muy bajo/alto
# Probar:
--lr 5e-5   # Si no mejora, probar más bajo
--lr 3e-4   # Si converge muy lento, probar más alto
```

---

## 🚀 Pipeline Completo en Comandos

```bash
# 1. Analizar dataset
python scripts/analyze_dataset.py --data_dir ./data/train --output_dir ./analysis

# 2. (Revisar ./analysis/recommendations.txt y hacer mejoras al dataset)

# 3. Generar config óptima
python scripts/auto_config.py --data_dir ./data/train --output config_optimized.yaml

# 4. Quick test (5 minutos)
python scripts/train.py --config config_optimized.yaml --quick_test --no_wandb

# 5. Entrenamiento completo
python scripts/train.py --config config_optimized.yaml --experiment_name production_v1

# 6. Evaluación con TTA
python scripts/evaluate.py \
    --checkpoint ./checkpoints/best_model.pth \
    --data_dir ./data/test \
    --use_tta \
    --output_dir ./evaluation

# 7. (Opcional) Ensemble
# Entrenar 2-3 modelos más y luego:
python scripts/ensemble_predict.py \
    --checkpoints ./checkpoints/model1.pth ./checkpoints/model2.pth ./checkpoints/model3.pth \
    --data_dir ./data/test \
    --output ensemble_results.json
```

---

## 📚 Documentación Adicional

- **Detalles técnicos**: Ver [CLAUDE.md](CLAUDE.md)
- **Optimización avanzada**: Ver [OPTIMIZATION_GUIDE.md](OPTIMIZATION_GUIDE.md)
- **Configuración RTX 4060**: Ver [config/config_rtx4060.py](config/config_rtx4060.py)

---

¿Tienes alguna pregunta? Revisa primero:
1. `./analysis/recommendations.txt` - Recomendaciones específicas para tu dataset
2. `OPTIMIZATION_GUIDE.md` - Guía detallada de optimización
3. `CLAUDE.md` - Documentación técnica completa
