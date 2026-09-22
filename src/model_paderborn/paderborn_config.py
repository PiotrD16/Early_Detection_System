import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = BASE_DIR.parent.parent / "datasets" / "Paderborn"

WINDOW_SIZE = 1024
STEP_SIZE = 256
NUM_CLASSES = 3
BATCH_SIZE = 64
EPOCHS = 20
VAL_SPLIT = 0.15

D_MODEL = 64
NUM_HEADS = 4
FF_DIM = 128
TRANS_LAYERS = 2

CLASS_NAMES = ['Healthy', 'Inner Race Fault', 'Outer Race Fault']
MODEL_PATH = BASE_DIR / "best_model_resnet_trans.keras"