"""
Script de verificación de estructura de datos.
Muestra cómo el sistema interpretará tu dataset.

Uso:
    python verify_dataset.py --data_dir ./data/train
"""

import sys
from pathlib import Path
import argparse
from collections import Counter

# Extensiones válidas
VALID_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}


def verify_dataset_structure(data_dir: str):
    """
    Verifica y muestra estructura del dataset.
    
    Args:
        data_dir: Directorio raíz con datos
    """
    data_dir = Path(data_dir)
    
    if not data_dir.exists():
        print(f"❌ ERROR: {data_dir} no existe")
        return
    
    print("\n" + "="*70)
    print("VERIFICACIÓN DE ESTRUCTURA DE DATOS")
    print("="*70)
    print(f"Directorio: {data_dir.resolve()}")
    
    # Detectar clases (carpetas)
    classes = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    
    if not classes:
        print("\n❌ ERROR: No se encontraron carpetas de clases")
        return
    
    print(f"\n📊 Clases detectadas: {len(classes)}")
    print("-" * 70)
    
    # Información por clase
    total_images = 0
    class_info = {}
    extension_counter = Counter()
    
    for idx, class_name in enumerate(classes):
        class_dir = data_dir / class_name
        
        # Contar imágenes
        images = [
            f for f in class_dir.rglob("*") 
            if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS
        ]
        
        n_images = len(images)
        total_images += n_images
        class_info[class_name] = n_images
        
        # Contar extensiones
        for img in images:
            extension_counter[img.suffix.lower()] += 1
        
        # Imprimir info de clase
        status = "✅" if n_images >= 100 else "⚠️" if n_images >= 50 else "❌"
        print(f"{status} Clase {idx}: {class_name:20s} → {n_images:5d} imágenes")
    
    # Estadísticas generales
    print("\n" + "="*70)
    print("ESTADÍSTICAS GENERALES")
    print("="*70)
    print(f"Total de imágenes: {total_images}")
    print(f"Promedio por clase: {total_images / len(classes):.1f}")
    
    # Balance del dataset
    max_images = max(class_info.values())
    min_images = min(class_info.values())
    imbalance_ratio = max_images / min_images if min_images > 0 else float('inf')
    
    print(f"\nBalance del dataset:")
    print(f"  Clase con más imágenes: {max_images}")
    print(f"  Clase con menos imágenes: {min_images}")
    print(f"  Ratio de desbalanceo: {imbalance_ratio:.2f}x")
    
    if imbalance_ratio > 3:
        print("  ⚠️  ADVERTENCIA: Dataset muy desbalanceado")
        print("     → Considera usar class weights (automático en el trainer)")
        print("     → O aumentar data augmentation para clases minoritarias")
    elif imbalance_ratio > 1.5:
        print("  ⚠️  Dataset ligeramente desbalanceado")
        print("     → El sistema aplicará class weights automáticamente")
    else:
        print("  ✅ Dataset bien balanceado")
    
    # Formatos de imagen
    print(f"\nFormatos de imagen encontrados:")
    for ext, count in extension_counter.most_common():
        percentage = (count / total_images) * 100
        print(f"  {ext:8s}: {count:5d} ({percentage:5.1f}%)")
    
    # Recomendaciones
    print("\n" + "="*70)
    print("RECOMENDACIONES")
    print("="*70)
    
    issues = []
    
    # Verificar cantidad mínima
    for class_name, n_images in class_info.items():
        if n_images < 50:
            issues.append(f"❌ '{class_name}' tiene muy pocas imágenes ({n_images})")
            issues.append(f"   → Recomendado: mínimo 100, ideal 500+")
        elif n_images < 100:
            issues.append(f"⚠️  '{class_name}' tiene pocas imágenes ({n_images})")
            issues.append(f"   → Considera agregar más o usar augmentation heavy")
    
    # Verificar nomenclatura
    for class_name in classes:
        if class_name != class_name.lower():
            issues.append(f"⚠️  '{class_name}' usa mayúsculas")
            issues.append(f"   → Recomendado: '{class_name.lower()}' (lowercase)")
        
        if ' ' in class_name:
            issues.append(f"⚠️  '{class_name}' contiene espacios")
            issues.append(f"   → Recomendado: '{class_name.replace(' ', '_')}'")
    
    if issues:
        for issue in issues:
            print(issue)
    else:
        print("✅ No se encontraron problemas")
        print("✅ Dataset listo para entrenamiento")
    
    # Orden de clases (IMPORTANTE)
    print("\n" + "="*70)
    print("ORDEN DE CLASES (IMPORTANTE)")
    print("="*70)
    print("El sistema asignará índices en este orden (alfabético):")
    print()
    for idx, class_name in enumerate(classes):
        print(f"  Clase {idx}: {class_name}")
    
    print("\n💡 TIP: Para un orden diferente, especifica 'classes' en config/config.py")
    
    # Comando de entrenamiento sugerido
    print("\n" + "="*70)
    print("COMANDO SUGERIDO PARA ENTRENAR")
    print("="*70)
    
    # Determinar augmentation level
    avg_images = total_images / len(classes)
    if avg_images < 200:
        aug_level = "heavy"
    elif avg_images < 500:
        aug_level = "medium"
    else:
        aug_level = "light"
    
    # Determinar modelo
    if total_images < 1000:
        model = "convnext_tiny"
    elif total_images < 5000:
        model = "convnext_base"
    else:
        model = "convnext_large"
    
    print(f"""
python scripts/train.py \\
    --data_dir {data_dir} \\
    --model {model} \\
    --epochs 50 \\
    --batch_size 32 \\
    --augmentation {aug_level} \\
    --experiment_name banana_experiment
""")
    
    print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Verifica estructura de datos para entrenamiento"
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        required=True,
        help='Directorio con datos (debe contener carpetas por clase)'
    )
    
    args = parser.parse_args()
    verify_dataset_structure(args.data_dir)


if __name__ == '__main__':
    main()