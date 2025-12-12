#!/bin/bash

# ============================================================================
# PIPELINE AUTOMÁTICO COMPLETO - Clasificador de Enfermedades de Banano
# ============================================================================
#
# Este script ejecuta el pipeline completo de optimización:
# 1. Analiza el dataset
# 2. Limpia duplicados y corruptas
# 3. Genera configuración óptima
# 4. Hace quick test
# 5. Entrena el modelo
# 6. Evalúa resultados
#
# Uso:
#   ./run_pipeline.sh               # Ejecuta todo automáticamente
#   ./run_pipeline.sh --help        # Ver ayuda
#
# ============================================================================

set -e  # Salir si hay error

# Colores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Función para imprimir con color
print_step() {
    printf "${BLUE}========================================${NC}\n"
    printf "${BLUE}%s${NC}\n" "$1"
    printf "${BLUE}========================================${NC}\n"
}

print_success() {
    printf "${GREEN}✅ %s${NC}\n" "$1"
}

print_warning() {
    printf "${YELLOW}⚠️  %s${NC}\n" "$1"
}

print_error() {
    printf "${RED}❌ %s${NC}\n" "$1"
}

# Configuración por defecto
DATA_DIR="./data/train"
VAL_DIR="./data/val"
TEST_DIR="./data/test"
EXPERIMENT_NAME="pipeline_auto_$(date +%Y%m%d_%H%M%S)"
SKIP_CLEAN=false
SKIP_QUICK_TEST=false
DEVICE="auto"  # auto, cuda, mps, cpu

# Parsear argumentos
while [[ $# -gt 0 ]]; do
    case $1 in
        --data_dir)
            DATA_DIR="$2"
            shift 2
            ;;
        --experiment_name)
            EXPERIMENT_NAME="$2"
            shift 2
            ;;
        --skip-clean)
            SKIP_CLEAN=true
            shift
            ;;
        --skip-quick-test)
            SKIP_QUICK_TEST=true
            shift
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --help|-h)
            echo "Uso: ./run_pipeline.sh [opciones]"
            echo ""
            echo "Opciones:"
            echo "  --data_dir DIR           Directorio con datos de entrenamiento (default: ./data/train)"
            echo "  --experiment_name NAME   Nombre del experimento (default: pipeline_auto_TIMESTAMP)"
            echo "  --skip-clean             Saltar limpieza de dataset"
            echo "  --skip-quick-test        Saltar prueba rápida"
            echo "  --device DEVICE          Dispositivo: auto, cuda, mps, cpu (default: auto)"
            echo "  --help, -h               Mostrar esta ayuda"
            exit 0
            ;;
        *)
            print_error "Argumento desconocido: $1"
            echo "Usa --help para ver opciones"
            exit 1
            ;;
    esac
done

# Banner
echo ""
echo "╔════════════════════════════════════════════════════════════════════╗"
echo "║                                                                    ║"
echo "║       🍌 PIPELINE AUTOMÁTICO - CLASIFICADOR DE ENFERMEDADES       ║"
echo "║                                                                    ║"
echo "╚════════════════════════════════════════════════════════════════════╝"
echo ""

# Verificar que estamos en el directorio correcto
if [ ! -f "check_system.py" ]; then
    print_error "No estás en el directorio del proyecto"
    echo "Navega a: banana_disease_classifier/"
    exit 1
fi

# Verificar que el venv está activado
if [ -z "$VIRTUAL_ENV" ]; then
    print_warning "Entorno virtual no detectado"
    echo "Activando venv..."

    if [ -d "venv" ]; then
        source venv/bin/activate
        print_success "Entorno virtual activado"
    else
        print_error "No se encontró venv/"
        echo "Crea el entorno virtual primero:"
        echo "  python -m venv venv"
        echo "  source venv/bin/activate"
        echo "  pip install -r requirements.txt"
        exit 1
    fi
fi

# Verificar sistema
print_step "PASO 0: Verificación del Sistema"
python3 check_system.py

if [ $? -ne 0 ]; then
    print_error "Verificación del sistema falló"
    echo "Instala las dependencias:"
    echo "  pip install -r requirements.txt"
    exit 1
fi

print_success "Sistema verificado"
echo ""

# Verificar que existe el dataset
if [ ! -d "$DATA_DIR" ]; then
    print_error "No se encuentra el directorio: $DATA_DIR"
    echo "Crea la estructura de carpetas:"
    echo "  data/"
    echo "  ├── train/"
    echo "  │   ├── cordana/"
    echo "  │   ├── healthy/"
    echo "  │   ├── pestalotiopsis/"
    echo "  │   └── sigatoka/"
    echo "  ├── val/"
    echo "  └── test/"
    exit 1
fi

# ============================================================================
# PASO 1: Análisis de Dataset
# ============================================================================
print_step "PASO 1: Análisis de Dataset"
echo "Analizando: $DATA_DIR"
echo ""

python3 scripts/analyze_dataset.py \
    --data_dir "$DATA_DIR" \
    --output_dir ./analysis

if [ $? -ne 0 ]; then
    print_error "Error en análisis de dataset"
    exit 1
fi

print_success "Análisis completado"
echo ""
print_warning "REVISA las recomendaciones:"
echo "  cat ./analysis/recommendations.txt"
echo ""

read -p "¿Continuar con la limpieza? (s/n): " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Ss]$ ]]; then
    print_warning "Pipeline detenido por el usuario"
    exit 0
fi

# ============================================================================
# PASO 2: Limpieza de Dataset
# ============================================================================
if [ "$SKIP_CLEAN" = false ]; then
    print_step "PASO 2: Limpieza de Dataset"

    echo "Ejecutando dry-run primero..."
    python3 scripts/clean_dataset.py \
        --data_dir "$DATA_DIR" \
        --dry_run

    echo ""
    read -p "¿Ejecutar limpieza real? (s/n): " -n 1 -r
    echo

    if [[ $REPLY =~ ^[Ss]$ ]]; then
        python3 scripts/clean_dataset.py \
            --data_dir "$DATA_DIR"

        if [ $? -ne 0 ]; then
            print_error "Error en limpieza de dataset"
            exit 1
        fi

        print_success "Dataset limpiado"
        print_warning "Backup guardado en: ${DATA_DIR}_backup"
    else
        print_warning "Limpieza omitida"
    fi
else
    print_warning "PASO 2: Limpieza omitida (--skip-clean)"
fi

echo ""

# ============================================================================
# PASO 3: Generación de Comando de Entrenamiento Óptimo
# ============================================================================
print_step "PASO 3: Análisis de Dataset y Generación de Comando"

# Detectar dispositivo si es auto
if [ "$DEVICE" = "auto" ]; then
    print_warning "Detectando dispositivo..."

    # Verificar CUDA/MPS/CPU en un solo comando de Python
    DETECTED_DEVICE=$(python3 -c "
import torch
import sys

# Verificar en orden de preferencia
if torch.cuda.is_available():
    print('cuda', file=sys.stdout)
elif torch.backends.mps.is_available():
    print('mps', file=sys.stdout)
else:
    print('cpu', file=sys.stdout)
" 2>/dev/null)

    DEVICE="$DETECTED_DEVICE"

    # Mostrar resultado
    if [ "$DEVICE" = "cuda" ]; then
        print_success "GPU NVIDIA detectada (CUDA)"
    elif [ "$DEVICE" = "mps" ]; then
        print_success "Apple Silicon detectado (MPS)"
    else
        print_warning "Solo CPU disponible (será más lento)"
    fi
fi

echo ""
echo "Dispositivo seleccionado: $DEVICE"
echo ""

# Generar comando de entrenamiento directamente (SIN YAML)
# El script detecta automáticamente el device (cuda/mps/cpu)
python3 scripts/generate_train_command.py \
    --data_dir "$DATA_DIR" \
    --experiment_name "$EXPERIMENT_NAME" \
    --no_wandb \
    --output train_command.sh

if [ $? -ne 0 ]; then
    print_error "Error generando comando"
    exit 1
fi

# Mostrar el comando generado
echo ""
print_success "Comando generado en: train_command.sh"
echo ""
echo "Contenido del comando:"
echo ""
cat train_command.sh
echo ""

# ============================================================================
# PASO 4: Quick Test (Opcional)
# ============================================================================
if [ "$SKIP_QUICK_TEST" = false ]; then
    print_step "PASO 4: Prueba Rápida (5 minutos)"
    echo "Ejecutando 5 epochs para verificar..."
    echo ""

    # Extraer parámetros del comando generado y hacer quick test
    DATA_DIR_FROM_CMD=$(grep -oP '(?<=--data_dir )[^ \\]+' train_command.sh || grep -o '\--data_dir [^ \\]*' train_command.sh | cut -d' ' -f2)
    MODEL_FROM_CMD=$(grep -oP '(?<=--model )[^ \\]+' train_command.sh || grep -o '\--model [^ \\]*' train_command.sh | cut -d' ' -f2)
    BATCH_FROM_CMD=$(grep -oP '(?<=--batch_size )[^ \\]+' train_command.sh || grep -o '\--batch_size [^ \\]*' train_command.sh | cut -d' ' -f2)

    python3 scripts/train.py \
        --data_dir "$DATA_DIR_FROM_CMD" \
        --model "$MODEL_FROM_CMD" \
        --batch_size "$BATCH_FROM_CMD" \
        --device "$DEVICE" \
        --quick_test \
        --no_wandb

    if [ $? -ne 0 ]; then
        print_error "Quick test falló"
        echo ""
        echo "Posibles soluciones:"
        echo "  • Si error de memoria: Reducir batch_size"
        echo "  • Si error de MPS: Usar --device cpu"
        echo "  • Si error de imports: Verificar instalación con check_system.py"
        exit 1
    fi

    print_success "Quick test exitoso"
    echo ""
    read -p "¿Continuar con entrenamiento completo? (s/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Ss]$ ]]; then
        print_warning "Pipeline detenido por el usuario"
        print_warning "Puedes ejecutar el entrenamiento más tarde con:"
        echo ""
        cat train_command.sh
        echo ""
        exit 0
    fi
else
    print_warning "PASO 4: Quick test omitido (--skip-quick-test)"
fi

echo ""

# ============================================================================
# PASO 5: Entrenamiento Completo
# ============================================================================
print_step "PASO 5: Entrenamiento Completo"

# Estimar tiempo
if [ "$DEVICE" = "cuda" ]; then
    ESTIMATED_TIME="35-45 minutos (50 epochs)"
elif [ "$DEVICE" = "mps" ]; then
    ESTIMATED_TIME="40-60 minutos (50 epochs)"
else
    ESTIMATED_TIME="3-4 horas (30 epochs)"
fi

echo "Experimento: $EXPERIMENT_NAME"
echo "Dispositivo: $DEVICE"
echo "Tiempo estimado: $ESTIMATED_TIME"
echo ""
echo "Comando a ejecutar:"
cat train_command.sh
echo ""
print_warning "El entrenamiento empezará en 5 segundos..."
print_warning "Presiona Ctrl+C para cancelar"
sleep 5

echo ""
echo "🚀 Iniciando entrenamiento..."
echo ""

# Ejecutar el comando generado
bash train_command.sh

if [ $? -ne 0 ]; then
    print_error "Error durante entrenamiento"
    exit 1
fi

print_success "Entrenamiento completado"
echo ""

# ============================================================================
# PASO 6: Evaluación
# ============================================================================
print_step "PASO 6: Evaluación de Resultados"

# Buscar el mejor checkpoint
CHECKPOINT="./checkpoints/${EXPERIMENT_NAME}/best_model.pth"

if [ ! -f "$CHECKPOINT" ]; then
    # Buscar best_model.pth en checkpoints/
    CHECKPOINT=$(find ./checkpoints -name "best_model.pth" | head -n 1)

    if [ -z "$CHECKPOINT" ]; then
        print_error "No se encontró checkpoint del modelo"
        exit 1
    fi
fi

echo "Evaluando: $CHECKPOINT"
echo "Test set: $TEST_DIR"
echo ""

python3 scripts/evaluate.py \
    --checkpoint "$CHECKPOINT" \
    --data_dir "$TEST_DIR" \
    --device "$DEVICE" \
    --use_tta \
    --output_dir ./evaluation

if [ $? -ne 0 ]; then
    print_error "Error en evaluación"
    exit 1
fi

print_success "Evaluación completada"
echo ""

# ============================================================================
# RESUMEN FINAL
# ============================================================================
echo ""
echo "╔════════════════════════════════════════════════════════════════════╗"
echo "║                                                                    ║"
echo "║                    ✅ PIPELINE COMPLETADO                          ║"
echo "║                                                                    ║"
echo "╚════════════════════════════════════════════════════════════════════╝"
echo ""

print_success "Todos los pasos completados exitosamente"
echo ""
echo "📊 Resultados generados:"
echo "  • Análisis de dataset:    ./analysis/"
echo "  • Configuración óptima:   config_optimized.yaml"
echo "  • Modelo entrenado:       $CHECKPOINT"
echo "  • Evaluación:             ./evaluation/"
echo "  • Matriz de confusión:    ./evaluation/confusion_matrix.png"
echo ""
echo "📈 Revisar accuracy:"
echo "  cat ./evaluation/metrics.json"
echo ""
echo "🔍 Siguiente paso sugerido:"
echo "  Si accuracy <90%: Revisar ./analysis/recommendations.txt"
echo "  Si accuracy >=90%: ¡Modelo listo para usar!"
echo "  Para +1-3% accuracy: Entrenar ensemble (ver RESUMEN_FINAL.md)"
echo ""
print_success "¡Tu clasificador está listo! 🎉🍌"
echo ""
