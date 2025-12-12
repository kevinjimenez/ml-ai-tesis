
import torch
import timm
import albumentations as A
import captum
from PIL import Image
import numpy as np

print(' Todas las dependencias instaladas correctamente')
print(f'PyTorch: {torch.__version__}')
print(f'CUDA disponible: {torch.cuda.is_available()}')
print(f'timm: {timm.__version__}')
print(f'Albumentations: {A.__version__}')
print(f'Captum: {captum.__version__}')

if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
