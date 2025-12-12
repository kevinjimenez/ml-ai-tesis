"""
Genera automáticamente la configuración óptima basada en el dataset.

Uso:
    python scripts/auto_config.py --data_dir ./data/train --output config_optimized.yaml
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

import argparse
from collections import Counter
import torch

from config.config import Config


def count_images_per_class(data_dir):
    """Cuenta imágenes por clase."""
    data_dir = Path(data_dir)
    image_extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}

    class_counts = {}
    for class_dir in data_dir.iterdir():
        if class_dir.is_dir():
            count = sum(1 for f in class_dir.iterdir() if f.suffix in image_extensions)
            if count > 0:
                class_counts[class_dir.name] = count

    return class_counts


def get_gpu_memory():
    """Obtiene memoria GPU disponible en GB."""
    if not torch.cuda.is_available():
        return 0

    gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    return gpu_mem


def generate_optimal_config(data_dir, gpu_memory=None):
    """
    Genera configuración óptima basada en dataset y hardware.

    Args:
        data_dir: Directorio con datos
        gpu_memory: Memoria GPU en GB (None = auto-detect)

    Returns:
        Config optimizado
    """
    # Analizar dataset
    class_counts = count_images_per_class(data_dir)

    if not class_counts:
        raise ValueError(f"No se encontraron imágenes en {data_dir}")

    total_images = sum(class_counts.values())
    avg_images_per_class = total_images / len(class_counts)
    min_images = min(class_counts.values())
    max_images = max(class_counts.values())
    imbalance_ratio = max_images / min_images

    # Detectar GPU
    if gpu_memory is None:
        gpu_memory = get_gpu_memory()

    has_gpu = gpu_memory > 0

    print("="*70)
    print("ANÁLISIS DE DATASET Y HARDWARE")
    print("="*70)
    print(f"\nDataset:")
    print(f"  Total imágenes: {total_images}")
    print(f"  Clases: {len(class_counts)}")
    print(f"  Promedio imgs/clase: {avg_images_per_class:.0f}")
    print(f"  Ratio desbalance: {imbalance_ratio:.2f}x")

    print(f"\nHardware:")
    if has_gpu:
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {gpu_memory:.1f} GB")
    else:
        print(f"  GPU: No detectada (usando CPU)")

    # Crear configuración base
    config = Config()
    config.data.classes = list(class_counts.keys())

    # ===== SELECCIÓN DE MODELO =====
    if avg_images_per_class < 500:
        # Dataset pequeño
        config.model.name = "convnext_tiny"
        config.training.epochs = 30
        config.data.augmentation_level = "heavy"
        dataset_size = "small"
        expected_acc = "85-90%"
    elif avg_images_per_class < 1000:
        # Dataset mediano
        config.model.name = "convnext_small"
        config.training.epochs = 50
        config.data.augmentation_level = "medium"
        dataset_size = "medium"
        expected_acc = "90-93%"
    elif avg_images_per_class < 2000:
        # Dataset grande
        config.model.name = "convnext_base"
        config.training.epochs = 75
        config.data.augmentation_level = "medium"
        dataset_size = "large"
        expected_acc = "93-96%"
    else:
        # Dataset muy grande
        config.model.name = "convnext_large"
        config.training.epochs = 100
        config.data.augmentation_level = "medium"
        dataset_size = "very_large"
        expected_acc = "96-98%"

    # ===== BATCH SIZE SEGÚN GPU =====
    if not has_gpu:
        # CPU
        config.device = "cpu"
        config.training.batch_size = 8
        config.training.use_amp = False
        config.data.num_workers = 0
        config.model.name = "convnext_tiny"  # Forzar modelo pequeño en CPU
    elif gpu_memory < 6:
        # GPU pequeña (<6GB)
        config.training.batch_size = 8
        config.training.gradient_accumulation_steps = 4  # Effective batch = 32
        config.model.name = "convnext_tiny"
    elif gpu_memory < 8:
        # GPU mediana (6-8GB)
        config.training.batch_size = 16
        config.training.gradient_accumulation_steps = 2  # Effective batch = 32
        if config.model.name == "convnext_large":
            config.model.name = "convnext_base"  # Downgrade si no cabe
    elif gpu_memory < 12:
        # GPU buena (8-12GB) - RTX 4060, 3060
        config.training.batch_size = 32
        config.training.gradient_accumulation_steps = 1
        if config.model.name == "convnext_large":
            config.training.batch_size = 16
            config.training.gradient_accumulation_steps = 2
    else:
        # GPU excelente (>12GB)
        if config.model.name == "convnext_large":
            config.training.batch_size = 32
        else:
            config.training.batch_size = 64

    # ===== AJUSTES PARA DESBALANCE =====
    if imbalance_ratio > 3:
        print(f"\n⚠️ Dataset MUY desbalanceado ({imbalance_ratio:.2f}x)")
        print("  - Class weights se aplicarán automáticamente")
        print("  - Considera augmentation 'heavy' en clases minoritarias")

        # Aumentar augmentation si dataset pequeño Y desbalanceado
        if dataset_size == "small":
            config.data.augmentation_level = "heavy"

    # ===== LEARNING RATE =====
    if dataset_size == "small":
        config.training.learning_rate = 5e-5
    elif dataset_size in ["medium", "large"]:
        config.training.learning_rate = 1e-4
    else:
        config.training.learning_rate = 8e-5

    # ===== REGULARIZACIÓN =====
    if dataset_size == "small":
        # Más regularización para datasets pequeños
        config.model.drop_rate = 0.3
        config.training.weight_decay = 5e-5
        config.training.use_mixup = True
        config.training.mixup_alpha = 0.3
        config.training.use_cutmix = True
        config.training.early_stopping_patience = 8
    else:
        # Regularización estándar
        config.model.drop_rate = 0.2
        config.training.weight_decay = 1e-5
        config.training.use_mixup = True
        config.training.mixup_alpha = 0.2
        config.training.use_cutmix = True
        config.training.early_stopping_patience = 12

    # ===== SCHEDULER =====
    config.training.scheduler = "cosine"
    config.training.warmup_epochs = min(5, config.training.epochs // 10)

    # ===== LOGGING =====
    config.logging.use_wandb = True
    config.logging.log_interval = 10

    # Resumen
    print("\n" + "="*70)
    print("CONFIGURACIÓN GENERADA")
    print("="*70)
    print(f"\nModelo:")
    print(f"  Arquitectura: {config.model.name}")
    print(f"  Épocas: {config.training.epochs}")
    print(f"  Batch size: {config.training.batch_size}")
    if config.training.gradient_accumulation_steps > 1:
        effective_batch = config.training.batch_size * config.training.gradient_accumulation_steps
        print(f"  Gradient accumulation: {config.training.gradient_accumulation_steps}")
        print(f"  Effective batch size: {effective_batch}")
    print(f"  Learning rate: {config.training.learning_rate}")

    print(f"\nData:")
    print(f"  Augmentation: {config.data.augmentation_level}")
    print(f"  Clases: {len(config.data.classes)}")

    print(f"\nRegularización:")
    print(f"  Dropout: {config.model.drop_rate}")
    print(f"  Weight decay: {config.training.weight_decay}")
    print(f"  Mixup: {config.training.use_mixup}")
    print(f"  CutMix: {config.training.use_cutmix}")
    print(f"  Early stopping patience: {config.training.early_stopping_patience}")

    print(f"\nPrecisión esperada: {expected_acc}")

    print("\n" + "="*70)

    return config


def main():
    parser = argparse.ArgumentParser(
        description='Genera configuración óptima automáticamente'
    )
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Directorio con datos de entrenamiento')
    parser.add_argument('--output', type=str, default='config_optimized.yaml',
                       help='Archivo de salida para la configuración')
    parser.add_argument('--gpu_memory', type=float, default=None,
                       help='Memoria GPU en GB (auto-detect si no se especifica)')

    args = parser.parse_args()

    # Generar configuración
    config = generate_optimal_config(args.data_dir, args.gpu_memory)

    # Guardar
    config.save(args.output)

    print(f"\n✅ Configuración guardada en: {args.output}")
    print(f"\nPara entrenar con esta configuración:")
    print(f"  python scripts/train.py --config {args.output}")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n⚠️ Generación interrumpida")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
