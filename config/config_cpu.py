"""
Configuración optimizada para entrenamiento en CPU (sin GPU).

Uso:
    from config.config_cpu import get_cpu_config
    config = get_cpu_config()

IMPORTANTE:
- CPU es ~10-20x más lento que GPU
- Usar modelos pequeños (mobilenetv3, efficientnet_b0)
- Batch size pequeño (4-8)
- num_workers = 0
- NO usar mixed precision (AMP)
"""

import os
import torch
from dataclasses import dataclass
from typing import List
from config.config import (
    Config, DataConfig, ModelConfig,
    TrainingConfig, LoggingConfig, InterpretabilityConfig
)


def get_cpu_config(mode: str = "standard") -> Config:
    """
    Configuración optimizada para CPU.

    Args:
        mode: "fast" (más rápido, menor accuracy),
              "standard" (balance),
              "accurate" (más lento, mejor accuracy)

    Returns:
        Config optimizado para CPU
    """

    # Detectar número de cores
    num_cores = os.cpu_count() or 4

    # Configurar threads de PyTorch
    torch.set_num_threads(num_cores)

    # Configuraciones por modo
    modes = {
        "fast": {
            "model": "mobilenetv3_small_100",
            "batch_size": 8,
            "epochs": 20,
            "augmentation": "light",
            "description": "Rápido - 1-2 horas (20 epochs)"
        },
        "standard": {
            "model": "efficientnet_b0",
            "batch_size": 8,
            "epochs": 30,
            "augmentation": "light",
            "description": "Estándar - 3-4 horas (30 epochs)"
        },
        "accurate": {
            "model": "convnext_tiny",
            "batch_size": 4,
            "epochs": 50,
            "augmentation": "medium",
            "description": "Preciso - 6-8 horas (50 epochs)"
        }
    }

    mode_config = modes.get(mode, modes["standard"])

    # Data config
    data_config = DataConfig(
        data_dir="./data",
        train_dir="train",
        val_dir="val",
        test_dir="test",
        classes=["cordana", "healthy", "pestalotiopsis", "sigatoka"],
        image_size=(224, 224),

        # CRÍTICO PARA CPU
        num_workers=0,  # ✅ SIEMPRE 0 en CPU
        pin_memory=False,  # ✅ No aplicable en CPU

        use_augmentation=True,
        augmentation_level=mode_config["augmentation"]
    )

    # Model config
    model_config = ModelConfig(
        name=mode_config["model"],
        pretrained=True,
        num_classes=4,

        # Regularización
        drop_rate=0.2,
        drop_path_rate=0.1,

        # Custom head
        use_custom_head=True,
        hidden_dims=[512, 256]
    )

    # Training config
    training_config = TrainingConfig(
        epochs=mode_config["epochs"],

        # Batch size pequeño para CPU
        batch_size=mode_config["batch_size"],
        gradient_accumulation_steps=1,

        # Optimizer
        optimizer="adamw",
        learning_rate=1e-4,
        weight_decay=1e-5,

        # LR Scheduler
        scheduler="cosine",
        warmup_epochs=3,
        min_lr=1e-7,

        # Loss
        loss_fn="cross_entropy",
        label_smoothing=0.1,

        # Regularización
        use_mixup=True,
        mixup_alpha=0.2,
        use_cutmix=True,
        cutmix_alpha=1.0,

        # ❌ CRÍTICO: NO mixed precision en CPU
        use_amp=False,  # AMP solo funciona en GPU

        # Gradient clipping
        max_grad_norm=1.0,

        # Early stopping
        early_stopping_patience=8,
        early_stopping_min_delta=0.001,

        # Checkpointing
        save_best_only=True,
        save_frequency=5
    )

    # Logging config - Reducido para menos overhead
    logging_config = LoggingConfig(
        use_wandb=False,  # ✅ Desactivado en CPU (reduce overhead)
        wandb_project="banana-disease-cpu",
        wandb_entity=None,
        wandb_tags=["cpu", mode_config["model"]],

        use_tensorboard=True,

        log_interval=50,  # ✅ Menos frecuente en CPU
        eval_interval=2,  # ✅ Validar cada 2 epochs

        output_dir="./outputs",
        checkpoint_dir="./checkpoints",
        log_dir="./logs",

        verbose=True
    )

    # Interpretability config
    interpretability_config = InterpretabilityConfig(
        methods=[
            "integrated_gradients",
            "gradcam"
        ],
        ig_steps=30,  # Reducido para CPU
        occlusion_size=15,
        save_visualizations=True,
        visualization_dir="./interpretations",
        num_examples_per_class=3  # Reducido para CPU
    )

    # Config completo
    config = Config(
        data=data_config,
        model=model_config,
        training=training_config,
        logging=logging_config,
        interpretability=interpretability_config,
        seed=42,
        device="cpu",  # ✅ CPU
        experiment_name=f"banana_cpu_{mode}"
    )

    return config


# Tabla de referencia de tiempos
CPU_PERFORMANCE = {
    "mobilenetv3_small_100": {
        "speed": "⚡⚡⚡⚡⚡ Muy rápido",
        "time_20_epochs": "1-2 horas (4 cores) / 45-90 min (8 cores)",
        "time_30_epochs": "1.5-3 horas (4 cores) / 1-2 horas (8 cores)",
        "accuracy": "88-92%",
        "recommended_for": "Experimentación rápida, pruebas"
    },
    "efficientnet_b0": {
        "speed": "⚡⚡⚡⚡ Rápido",
        "time_20_epochs": "2-3 horas (4 cores) / 1.5-2 horas (8 cores)",
        "time_30_epochs": "3-4 horas (4 cores) / 2-3 horas (8 cores)",
        "accuracy": "90-94%",
        "recommended_for": "Balance velocidad/precisión ✅"
    },
    "convnext_tiny": {
        "speed": "⚡⚡⚡ Medio",
        "time_20_epochs": "3-4 horas (4 cores) / 2-3 horas (8 cores)",
        "time_30_epochs": "5-6 horas (4 cores) / 3-4 horas (8 cores)",
        "accuracy": "92-95%",
        "recommended_for": "Máxima precisión en CPU"
    },
    "convnext_small": {
        "speed": "⚡⚡ Lento",
        "time_30_epochs": "8-10 horas (4 cores) / 5-7 horas (8 cores)",
        "accuracy": "94-96%",
        "recommended_for": "❌ NO recomendado para CPU"
    },
    "convnext_base": {
        "speed": "⚡ Muy lento",
        "time_30_epochs": "12-15 horas (4 cores) / 8-10 horas (8 cores)",
        "accuracy": "95-97%",
        "recommended_for": "❌ NO usar en CPU"
    }
}


def print_cpu_recommendations():
    """Imprime recomendaciones para CPU."""
    import platform

    num_cores = os.cpu_count() or 4

    print("\n" + "="*70)
    print("RECOMENDACIONES PARA ENTRENAMIENTO EN CPU")
    print("="*70)

    # Detectar sistema
    print(f"\n💻 Sistema: {platform.platform()}")
    print(f"   CPU cores: {num_cores}")
    print(f"   Threads PyTorch: {torch.get_num_threads()}")

    print("\n⚠️  ADVERTENCIA IMPORTANTE:")
    print("   CPU es aproximadamente 10-20x MÁS LENTO que GPU")
    print("   RTX 4060: 35-45 min (50 epochs)")
    print("   CPU (8 cores): 3-4 horas (30 epochs)")

    print("\n📊 TIEMPOS ESTIMADOS POR MODELO:")
    print("-"*70)
    print(f"{'Modelo':<25} {'Velocidad':>15} {'Tiempo (30 ep)':>25}")
    print("-"*70)

    for model, specs in CPU_PERFORMANCE.items():
        if "❌" not in specs["recommended_for"]:
            print(
                f"{model:<25} "
                f"{specs['speed']:>15s} "
                f"{specs.get('time_30_epochs', 'N/A'):>25s}"
            )

    print("-"*70)

    print("\n💡 CONFIGURACIONES RECOMENDADAS:")
    print("\n  1. RÁPIDA (1-2 horas):")
    print("     from config.config_cpu import get_cpu_config")
    print("     config = get_cpu_config('fast')")
    print("     # modelo: mobilenetv3_small_100, epochs: 20")

    print("\n  2. ESTÁNDAR (3-4 horas) ✅ RECOMENDADO:")
    print("     config = get_cpu_config('standard')")
    print("     # modelo: efficientnet_b0, epochs: 30")

    print("\n  3. PRECISA (6-8 horas):")
    print("     config = get_cpu_config('accurate')")
    print("     # modelo: convnext_tiny, epochs: 50")

    print("\n🔧 AJUSTES CRÍTICOS PARA CPU:")
    print("  ✅ device = 'cpu'")
    print("  ✅ use_amp = False  # AMP solo en GPU")
    print("  ✅ num_workers = 0  # Crítico para CPU")
    print("  ✅ pin_memory = False")
    print("  ✅ batch_size = 4-8  # Pequeño para CPU")
    print("  ✅ torch.set_num_threads(cores)  # Usar todos los cores")

    print("\n⚡ OPTIMIZACIONES ADICIONALES:")
    print("  • Desactivar Wandb (--no_wandb)")
    print("  • Augmentation light (menos overhead)")
    print("  • Logging menos frecuente (log_interval=50)")
    print("  • Validación cada 2 epochs (eval_interval=2)")

    print("\n🌐 ALTERNATIVAS SI CPU ES MUY LENTO:")
    print("  1. Google Colab (GPU T4 gratis):")
    print("     https://colab.research.google.com")
    print("  2. Kaggle Notebooks (GPU P100 gratis):")
    print("     https://www.kaggle.com/code")
    print("  3. AWS EC2 con GPU (p2.xlarge ~$0.90/hora)")
    print("  4. Lambda Labs (A100 ~$1.10/hora)")

    print("\n" + "="*70 + "\n")


# Ejemplo de uso
if __name__ == "__main__":
    # Mostrar recomendaciones
    print_cpu_recommendations()

    # Ejemplos de configuraciones
    print("\n" + "="*70)
    print("EJEMPLOS DE CONFIGURACIÓN")
    print("="*70)

    # Config rápida
    config_fast = get_cpu_config("fast")
    print(f"\n⚡ Configuración RÁPIDA:")
    print(f"  Device: {config_fast.device}")
    print(f"  Modelo: {config_fast.model.name}")
    print(f"  Batch size: {config_fast.training.batch_size}")
    print(f"  Epochs: {config_fast.training.epochs}")
    print(f"  Mixed precision: {config_fast.training.use_amp}")
    print(f"  num_workers: {config_fast.data.num_workers}")
    print(f"  Tiempo estimado: 1-2 horas")

    # Config estándar
    config_standard = get_cpu_config("standard")
    print(f"\n✅ Configuración ESTÁNDAR (RECOMENDADA):")
    print(f"  Device: {config_standard.device}")
    print(f"  Modelo: {config_standard.model.name}")
    print(f"  Batch size: {config_standard.training.batch_size}")
    print(f"  Epochs: {config_standard.training.epochs}")
    print(f"  Mixed precision: {config_standard.training.use_amp}")
    print(f"  num_workers: {config_standard.data.num_workers}")
    print(f"  Tiempo estimado: 3-4 horas")

    # Config precisa
    config_accurate = get_cpu_config("accurate")
    print(f"\n🎯 Configuración PRECISA:")
    print(f"  Device: {config_accurate.device}")
    print(f"  Modelo: {config_accurate.model.name}")
    print(f"  Batch size: {config_accurate.training.batch_size}")
    print(f"  Epochs: {config_accurate.training.epochs}")
    print(f"  Mixed precision: {config_accurate.training.use_amp}")
    print(f"  num_workers: {config_accurate.data.num_workers}")
    print(f"  Tiempo estimado: 6-8 horas")

    print("\n" + "="*70 + "\n")
