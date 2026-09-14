from pathlib import Path
import torch_directml

Fs = 20_000
N = 2048
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
DEVICE = torch_directml.device()

# Directories
BASE_DIR = Path(__file__).resolve().parent
PATHDIR = BASE_DIR.parent.parent / "datasets" / "Nasa_Bearing" / "1st_test" / "1st_test"
SCALER_PATH = BASE_DIR / "scaler_v2.gz"
MODEL_PATH = BASE_DIR / "best_model_cnn.pt"