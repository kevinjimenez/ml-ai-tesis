"""
Configuración optimizada para Apple Silicon (M1, M2, M3, M4).
Usa Metal Performance Shaders (MPS) backend de PyTorch.

Uso:
    from config.config_apple_silicon import get_apple_silicon_config
    config = get_apple_silicon_config()

Compatible con:
- MacBook Air M1/M2/M3
- MacBook Pro M1/M2/M3/M4 Pro/M4 Max
- Mac Mini M1/M2/M4
- Mac Studio M1/M2 Max/Ultra
- iMac M1/M3/M4
"""

from dataclasses import dataclass
from typing import List
from config.config import (
    Config, DataConfig, ModelConfig,
    TrainingConfig, LoggingConfig, InterpretabilityConfig
)


def get_apple_silicon_config(chip: str = "auto") -> Config:
    """
    Configuración optimizada para Apple Silicon.

    Args:
        chip: "m1", "m2", "m3", "m4", "m4_pro", "m4_max", o "auto" (detecta automáticamente)

    Optimizaciones para Apple Silicon:
    - Device: "mps" (Metal Performance Shaders)
    - NO mixed precision (MPS no soporta AMP actualmente)
    - Batch size optimizado para memoria unificada
    - num_workers: 0 (mejor rendimiento en Mac)
    - pin_memory: False (no aplicable en MPS)

    Returns:
        Config optimizado para Apple Silicon
    """

    # Detectar chip si es auto
    if chip == "auto":
        import platform
        chip_info = platform.processor()
        if "arm" in chip_info.lower():
            # Intentar detectar modelo específico
            try:
                import subprocess
                result = subprocess.run(
                    ["sysctl", "-n", "machdep.cpu.brand_string"],
                    capture_output=True,
                    text=True
                )
                chip_name = result.stdout.strip().lower()

                if "m4" in chip_name:
                    if "max" in chip_name:
                        chip = "m4_max"
                    elif "pro" in chip_name:
                        chip = "m4_pro"
                    else:
                        chip = "m4"
                elif "m3" in chip_name:
                    chip = "m3"
                elif "m2" in chip_name:
                    chip = "m2"
                else:
                    chip = "m1"
            except:
                chip = "m1"  # Default conservador

    # Configuración según chip
    chip_configs = {
        "m1": {
            "batch_size": 16,
            "model": "convnext_small",
            "memory_gb": 8,
            "description": "M1 (8GB unified memory)"
        },
        "m2": {
            "batch_size": 20,
            "model": "convnext_small",
            "memory_gb": 8,
            "description": "M2 (8GB unified memory)"
        },
        "m3": {
            "batch_size": 24,
            "model": "convnext_base",
            "memory_gb": 8,
            "description": "M3 (8GB unified memory)"
        },
        "m4": {
            "batch_size": 32,
            "model": "convnext_base",
            "memory_gb": 16,
            "description": "M4 (16GB unified memory)"
        },
        "m4_pro": {
            "batch_size": 48,
            "model": "convnext_base",
            "memory_gb": 24,
            "description": "M4 Pro (24GB unified memory)"
        },
        "m4_max": {
            "batch_size": 64,
            "model": "convnext_large",
            "memory_gb": 36,
            "description": "M4 Max (36GB+ unified memory)"
        }
    }

    chip_config = chip_configs.get(chip, chip_configs["m1"])

    # Data config
    data_config = DataConfig(
        data_dir="./data",
        train_dir="train",
        val_dir="val",
        test_dir="test",
        classes=["cordana", "healthy", "pestalotiopsis", "sigatoka"],
        image_size=(224, 224),

        # CRÍTICO PARA APPLE SILICON
        num_workers=0,  # ✅ MPS funciona mejor con num_workers=0
        pin_memory=False,  # ✅ No aplicable en MPS

        use_augmentation=True,
        augmentation_level="medium"
    )

    # Model config
    model_config = ModelConfig(
        name=chip_config["model"],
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
        epochs=50,

        # Batch size optimizado para memoria unificada
        batch_size=chip_config["batch_size"],
        gradient_accumulation_steps=1,

        # Optimizer
        optimizer="adamw",
        learning_rate=1e-4,
        weight_decay=1e-5,

        # LR Scheduler
        scheduler="cosine",
        warmup_epochs=5,
        min_lr=1e-7,

        # Loss
        loss_fn="cross_entropy",
        label_smoothing=0.1,

        # Regularización
        use_mixup=True,
        mixup_alpha=0.2,
        use_cutmix=True,
        cutmix_alpha=1.0,

        # ⚠️ CRÍTICO: MPS NO SOPORTA AMP (Mixed Precision)
        use_amp=False,  # ❌ DEBE estar en False para Apple Silicon

        # Gradient clipping
        max_grad_norm=1.0,

        # Early stopping
        early_stopping_patience=10,
        early_stopping_min_delta=0.001,

        # Checkpointing
        save_best_only=True,
        save_frequency=5
    )

    # Logging config
    logging_config = LoggingConfig(
        use_wandb=True,
        wandb_project="banana-disease-apple-silicon",
        wandb_entity=None,
        wandb_tags=["apple_silicon", chip, chip_config["model"]],

        use_tensorboard=True,

        log_interval=10,
        eval_interval=1,

        output_dir="./outputs",
        checkpoint_dir="./checkpoints",
        log_dir="./logs",

        verbose=True
    )

    # Interpretability config
    interpretability_config = InterpretabilityConfig(
        methods=[
            "integrated_gradients",
            "gradcam",
            "occlusion"
        ],
        ig_steps=50,
        occlusion_size=15,
        save_visualizations=True,
        visualization_dir="./interpretations",
        num_examples_per_class=5
    )

    # Config completo
    config = Config(
        data=data_config,
        model=model_config,
        training=training_config,
        logging=logging_config,
        interpretability=interpretability_config,
        seed=42,
        device="mps",  # ✅ Metal Performance Shaders
        experiment_name=f"banana_{chip}_experiment"
    )

    return config


def get_apple_silicon_light_config(chip: str = "auto") -> Config:
    """
    Configuración ligera para Apple Silicon.

    Usar para:
    - Pruebas rápidas
    - Datasets pequeños
    - Macs con 8GB RAM
    """
    config = get_apple_silicon_config(chip)

    # Modelo más pequeño
    config.model.name = "convnext_tiny"

    # Batch size ajustado
    if chip in ["m1", "m2"]:
        config.training.batch_size = 24
    elif chip == "m3":
        config.training.batch_size = 32
    else:
        config.training.batch_size = 48

    # Menos épocas
    config.training.epochs = 30

    # Augmentation más ligero
    config.data.augmentation_level = "light"

    config.experiment_name = f"banana_{chip}_light"

    return config


def get_apple_silicon_heavy_config(chip: str = "auto") -> Config:
    """
    Configuración pesada para Apple Silicon.

    Usar para:
    - Producción
    - Máxima precisión
    - Macs con ≥24GB RAM (M4 Pro/Max)
    """
    config = get_apple_silicon_config(chip)

    # Solo para chips potentes
    if chip in ["m4_pro", "m4_max"]:
        config.model.name = "convnext_large"
        config.training.batch_size = 48 if chip == "m4_pro" else 64
    elif chip == "m4":
        config.model.name = "convnext_base"
        config.training.batch_size = 32
    else:
        # M1/M2/M3: usar base pero batch pequeño
        config.model.name = "convnext_base"
        config.training.batch_size = 16

    # Más épocas
    config.training.epochs = 100

    # Augmentation más agresivo
    config.data.augmentation_level = "heavy"

    # Early stopping más paciente
    config.training.early_stopping_patience = 15

    config.experiment_name = f"banana_{chip}_heavy"

    return config


# Tabla de referencia de rendimiento
APPLE_SILICON_PERFORMANCE = {
    "M1": {
        "cores_gpu": 8,
        "memory_unified": "8-16GB",
        "batch_size_recommended": 16,
        "model_recommended": "convnext_small",
        "training_time_50epochs": "60-90 min",
        "vs_rtx4060": "~70% velocidad"
    },
    "M2": {
        "cores_gpu": 10,
        "memory_unified": "8-24GB",
        "batch_size_recommended": 20,
        "model_recommended": "convnext_small",
        "training_time_50epochs": "50-70 min",
        "vs_rtx4060": "~80% velocidad"
    },
    "M3": {
        "cores_gpu": 10,
        "memory_unified": "8-24GB",
        "batch_size_recommended": 24,
        "model_recommended": "convnext_base",
        "training_time_50epochs": "45-60 min",
        "vs_rtx4060": "~85% velocidad"
    },
    "M4": {
        "cores_gpu": 10,
        "memory_unified": "16-24GB",
        "batch_size_recommended": 32,
        "model_recommended": "convnext_base",
        "training_time_50epochs": "40-50 min",
        "vs_rtx4060": "~90% velocidad"
    },
    "M4 Pro": {
        "cores_gpu": 20,
        "memory_unified": "24-48GB",
        "batch_size_recommended": 48,
        "model_recommended": "convnext_base",
        "training_time_50epochs": "30-40 min",
        "vs_rtx4060": "~110% velocidad (más rápido)"
    },
    "M4 Max": {
        "cores_gpu": 40,
        "memory_unified": "36-128GB",
        "batch_size_recommended": 64,
        "model_recommended": "convnext_large",
        "training_time_50epochs": "25-35 min",
        "vs_rtx4060": "~140% velocidad (mucho más rápido)"
    }
}


def print_apple_silicon_recommendations():
    """Imprime recomendaciones para Apple Silicon."""
    import platform

    print("\n" + "="*70)
    print("RECOMENDACIONES PARA APPLE SILICON (M1/M2/M3/M4)")
    print("="*70)

    # Detectar sistema
    try:
        import subprocess
        result = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True
        )
        chip_name = result.stdout.strip()
        print(f"\n🖥️  Sistema detectado: {chip_name}")
    except:
        print(f"\n🖥️  Sistema: {platform.platform()}")

    print("\n📊 RENDIMIENTO ESPERADO POR CHIP:")
    print("-"*70)
    print(f"{'Chip':<12} {'GPU Cores':>10} {'Batch':>8} {'Modelo':>15} {'Tiempo (50 ep)':>15}")
    print("-"*70)

    for chip, specs in APPLE_SILICON_PERFORMANCE.items():
        print(
            f"{chip:<12} "
            f"{specs['cores_gpu']:>10d} "
            f"{specs['batch_size_recommended']:>8d} "
            f"{specs['model_recommended']:>15s} "
            f"{specs['training_time_50epochs']:>15s}"
        )

    print("-"*70)

    print("\n⚠️  DIFERENCIAS CLAVE vs NVIDIA:")
    print("  1. Device: 'mps' (Metal Performance Shaders) en lugar de 'cuda'")
    print("  2. Mixed Precision (AMP): NO DISPONIBLE - use_amp=False")
    print("  3. num_workers: 0 (mejor rendimiento en Mac)")
    print("  4. pin_memory: False (no aplicable)")
    print("  5. Memoria unificada: CPU y GPU comparten RAM")

    print("\n✅ VENTAJAS DE APPLE SILICON:")
    print("  • Memoria unificada: acceso más rápido a datos")
    print("  • Eficiencia energética: ~3x más eficiente que GPUs NVIDIA")
    print("  • Batch sizes grandes con suficiente RAM")
    print("  • M4 Pro/Max: competitivos con RTX 4060/4070")

    print("\n⚠️  LIMITACIONES:")
    print("  • Sin mixed precision (AMP): ~30% más lento que con AMP")
    print("  • MPS aún en desarrollo: algunos ops no optimizados")
    print("  • M1/M2 base: ~30% más lentos que RTX 4060")

    print("\n💡 RECOMENDACIONES:")
    print("  • M1/M2 (8GB): convnext_tiny o convnext_small, batch_size=16-20")
    print("  • M3 (8GB): convnext_small, batch_size=24")
    print("  • M4 (16GB): convnext_base, batch_size=32 ✅")
    print("  • M4 Pro (24GB): convnext_base, batch_size=48")
    print("  • M4 Max (36GB+): convnext_large, batch_size=64")

    print("\n🚀 CÓMO VERIFICAR QUE MPS ESTÁ DISPONIBLE:")
    print("  python -c \"import torch; print(f'MPS disponible: {torch.backends.mps.is_available()}')\"")

    print("\n📝 USO RECOMENDADO:")
    print("  from config.config_apple_silicon import get_apple_silicon_config")
    print("  config = get_apple_silicon_config('m4')  # o 'auto' para detectar")
    print("  # config ya tiene device='mps', use_amp=False, etc.")

    print("\n" + "="*70 + "\n")


# Verificar disponibilidad de MPS
def check_mps_availability():
    """Verifica si MPS está disponible en el sistema."""
    try:
        import torch

        print("\n" + "="*70)
        print("VERIFICACIÓN DE METAL PERFORMANCE SHADERS (MPS)")
        print("="*70)

        print(f"\nPyTorch version: {torch.__version__}")

        if torch.backends.mps.is_available():
            print("\n✅ MPS está DISPONIBLE")
            print("   Tu Mac puede usar aceleración por GPU para entrenamiento")

            if torch.backends.mps.is_built():
                print("✅ MPS está COMPILADO en PyTorch")
            else:
                print("⚠️  MPS no está compilado (actualiza PyTorch)")

            # Probar crear tensor en MPS
            try:
                device = torch.device("mps")
                x = torch.randn(10, 10, device=device)
                y = x @ x.T
                print("✅ Test de MPS: EXITOSO")
                print(f"   Device: {device}")
            except Exception as e:
                print(f"❌ Test de MPS falló: {e}")

        else:
            print("\n❌ MPS NO está disponible")
            print("   Posibles razones:")
            print("   • No estás en un Mac con Apple Silicon")
            print("   • macOS < 12.3 (actualiza a macOS 12.3+)")
            print("   • PyTorch < 1.12 (actualiza PyTorch)")
            print("\n   Instalar PyTorch con soporte MPS:")
            print("   pip install --upgrade torch torchvision torchaudio")

        print("\n" + "="*70 + "\n")

        return torch.backends.mps.is_available()

    except ImportError:
        print("❌ PyTorch no está instalado")
        return False


# Ejemplo de uso
if __name__ == "__main__":
    # Verificar MPS
    check_mps_availability()

    # Mostrar recomendaciones
    print_apple_silicon_recommendations()

    # Ejemplo de configs
    print("\n" + "="*70)
    print("EJEMPLOS DE CONFIGURACIÓN")
    print("="*70)

    # Config estándar (auto-detecta)
    config = get_apple_silicon_config("auto")
    print(f"\n📋 Configuración AUTO-DETECTADA:")
    print(f"  Chip: {config.experiment_name}")
    print(f"  Device: {config.device}")
    print(f"  Modelo: {config.model.name}")
    print(f"  Batch size: {config.training.batch_size}")
    print(f"  Mixed precision (AMP): {config.training.use_amp}")
    print(f"  num_workers: {config.data.num_workers}")

    # Config para M4
    config_m4 = get_apple_silicon_config("m4")
    print(f"\n📋 Configuración M4:")
    print(f"  Modelo: {config_m4.model.name}")
    print(f"  Batch size: {config_m4.training.batch_size}")

    # Config para M4 Max
    config_m4_max = get_apple_silicon_heavy_config("m4_max")
    print(f"\n📋 Configuración M4 Max (heavy):")
    print(f"  Modelo: {config_m4_max.model.name}")
    print(f"  Batch size: {config_m4_max.training.batch_size}")
    print(f"  Epochs: {config_m4_max.training.epochs}")
