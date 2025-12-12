python scripts/train.py \
    --data_dir ./data/train \
    --model convnext_tiny \
    --batch_size 32 \
    --epochs 30 \
    --lr 5e-05 \
    --augmentation heavy \
    --device mps \
    --experiment_name pipeline_auto_20251212_150439 \
    --no_wandb
