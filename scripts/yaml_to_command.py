#!/usr/bin/env python3
"""
Convierte config YAML a comando de train.py.

Uso:
    python scripts/yaml_to_command.py config_optimized.yaml --device mps
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

import argparse
import yaml


def yaml_to_command(yaml_path, device=None, experiment_name=None, no_wandb=False):
    """
    Convierte configuración YAML a comando de train.py.

    Args:
        yaml_path: Path al archivo YAML
        device: Device a usar (sobrescribe YAML)
        experiment_name: Nombre del experimento (sobrescribe YAML)
        no_wandb: Desactivar wandb

    Returns:
        Comando completo como string
    """
    # Cargar YAML
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)

    # Extraer parámetros del YAML
    data_dir = config.get('data', {}).get('data_dir', './data')
    train_dir = config.get('data', {}).get('train_dir', 'train')
    full_data_dir = f"{data_dir}/{train_dir}"

    model = config.get('model', {}).get('name', 'convnext_base')
    epochs = config.get('training', {}).get('epochs', 50)
    batch_size = config.get('training', {}).get('batch_size', 32)
    lr = config.get('training', {}).get('learning_rate', 1e-4)
    augmentation = config.get('data', {}).get('augmentation_level', 'medium')

    device_from_yaml = config.get('device', 'cuda')
    experiment_from_yaml = config.get('experiment_name', 'banana_experiment')
    use_wandb = config.get('logging', {}).get('use_wandb', True)

    # Sobrescribir con argumentos
    final_device = device if device else device_from_yaml
    final_experiment = experiment_name if experiment_name else experiment_from_yaml
    final_no_wandb = no_wandb or not use_wandb

    # Construir comando
    cmd_parts = [
        "python scripts/train.py \\",
        f"    --data_dir {full_data_dir} \\",
        f"    --model {model} \\",
        f"    --batch_size {batch_size} \\",
        f"    --epochs {epochs} \\",
        f"    --lr {lr} \\",
        f"    --augmentation {augmentation} \\",
        f"    --device {final_device} \\",
        f"    --experiment_name {final_experiment}"
    ]

    if final_no_wandb:
        cmd_parts[-1] += " \\"
        cmd_parts.append("    --no_wandb")

    return "\n".join(cmd_parts)


def main():
    parser = argparse.ArgumentParser(
        description='Convierte config YAML a comando de train.py'
    )
    parser.add_argument('yaml_file', type=str,
                       help='Archivo YAML de configuración')
    parser.add_argument('--device', type=str, default=None,
                       choices=['cuda', 'mps', 'cpu'],
                       help='Device (sobrescribe YAML)')
    parser.add_argument('--experiment_name', type=str, default=None,
                       help='Nombre del experimento (sobrescribe YAML)')
    parser.add_argument('--no_wandb', action='store_true',
                       help='Desactivar wandb')
    parser.add_argument('--output', type=str, default=None,
                       help='Guardar comando en archivo (opcional)')

    args = parser.parse_args()

    # Generar comando
    command = yaml_to_command(
        args.yaml_file,
        device=args.device,
        experiment_name=args.experiment_name,
        no_wandb=args.no_wandb
    )

    # Imprimir
    print("\n" + "="*70)
    print("COMANDO DE ENTRENAMIENTO GENERADO")
    print("="*70)
    print()
    print(command)
    print()
    print("="*70)

    # Guardar si se especificó output
    if args.output:
        with open(args.output, 'w') as f:
            f.write(command + "\n")
        print(f"\n✅ Comando guardado en: {args.output}")
        print(f"\nPara ejecutar:")
        print(f"  bash {args.output}")
    else:
        print("\nPara ejecutar, copia y pega el comando de arriba.")

    print()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n⚠️ Cancelado")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
