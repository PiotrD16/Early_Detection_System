from pathlib import Path
import torch_directml

FS = 50000
N = 2048
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.0005
DEVICE = torch_directml.device()

# Ścieżki do folderów z danymi (dostosuj, jeśli masz inną strukturę)
BASE_DIR = Path(__file__).resolve().parent
MAFAULDA_ROOT = BASE_DIR.parent.parent / "datasets" / "MaFaulDa" / "mafaulda"

NORMAL_DIR = MAFAULDA_ROOT / "normal"
IMBALANCE_DIR = MAFAULDA_ROOT / "imbalance"
MISALIGNMENT_H_DIR = MAFAULDA_ROOT / "horizontal-misalignment"
UNDERHANG_DIR = MAFAULDA_ROOT / "underhang"
OVERHANG_DIR = MAFAULDA_ROOT / "overhang"

SCALER_PATH = BASE_DIR / "scaler_mafaulda.gz"
MODEL_PATH = BASE_DIR / "best_model_mafaulda.pt"