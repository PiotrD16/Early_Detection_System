from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
from przygotowanie_danych.paderborn_prep import get_paderborn_representations

data = get_paderborn_representations()
representations = data["features"]
features = (
    "RMS",
    "Kurtosis",
    "Skewness",
    "Crest_Factor",
    "Margin_Factor",
    "Shape_Factor",
    "Freq_Centroid",
    "Freq_RMS",
    "BPFO_Energy",
    "BPFI_Energy",
)
frame = pd.DataFrame(
    np.concatenate((representations[0], representations[1], representations[2])),
    columns=[f"Vibration_{name}" for name in features],
)
frame["Is_Anomaly"] = np.concatenate(
    (
        np.zeros(len(representations[0]), dtype=np.int64),
        representations[3],
        representations[4],
    )
)

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, name in zip(
    axes.flat, ("RMS", "Kurtosis", "BPFO_Energy", "BPFI_Energy")
):
    sns.boxplot(data=frame, x="Is_Anomaly", y=f"Vibration_{name}", ax=ax)
    ax.set_xlabel("Usterka (0 = zdrowe, 1 = anomalia)")
plt.tight_layout()
plt.show()
