import sys
import torch
import torchaudio
import numpy as np
import pandas as pd

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("TorchAudio:", torchaudio.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
