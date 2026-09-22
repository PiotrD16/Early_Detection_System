from pathlib import Path
import torch_directml

FS = 64000
N = 2048
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001
DEVICE = torch_directml.device()

BASE_DIR = Path(__file__).resolve().parent
PADERBORN_ROOT = BASE_DIR.parent.parent / "datasets" / "Paderborn"

HEALTHY_DIR = PADERBORN_ROOT / "K001" 

SCALER_PATH = BASE_DIR / "scaler_paderborn.gz"
MODEL_PATH = BASE_DIR / "best_model_paderborn.pt"