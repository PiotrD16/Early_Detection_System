import pandas as pd
import numpy as np
from pathlib import Path

# Dataset Directory
BASE_DIR = Path(__file__).resolve().parent
PATHDIR = BASE_DIR.parent.parent / "datasets" / "Nasa_Bearing" / "1st_test" / "1st_test"
print(PATHDIR)