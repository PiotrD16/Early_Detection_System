from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
from przygotowanie_danych.mafaulda_prep import get_mafaulda_representations

data = get_mafaulda_representations()
channel_features = (
    "RMS",
    "Kurtosis",
    "Skewness",
    "Crest_Factor",
    "Margin_Factor",
    "Shape_Factor",
    "Freq_Centroid",
    "Freq_RMS",
)
names = ["Rotation_Frequency"] + [
    f"{axis}_{feature}"
    for axis in (
        "Underhang_Axial",
        "Underhang_Radial",
        "Underhang_Tangential",
    )
    for feature in channel_features
]
representations = data["features"]
frame = pd.DataFrame(
    np.concatenate((representations[0], representations[1], representations[2])),
    columns=names,
)
labels = np.concatenate(
    (
        np.zeros(len(representations[0]), dtype=np.int64),
        representations[3],
        representations[4],
    )
)
frame["Is_Anomaly"] = labels

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.boxplot(data=frame, x="Is_Anomaly", y="Underhang_Axial_RMS", ax=axes[0])
sns.boxplot(data=frame, x="Is_Anomaly", y="Underhang_Radial_Freq_Centroid", ax=axes[1])
axes[0].set_xlabel("Usterka (0 = zdrowe, 1 = anomalia)")
axes[1].set_xlabel("Usterka (0 = zdrowe, 1 = anomalia)")
plt.tight_layout()
plt.show()

correlation = frame.drop(columns="Is_Anomaly").corr(numeric_only=True)
sns.heatmap(correlation, vmin=-1, vmax=1, cmap="coolwarm")
plt.tight_layout()
plt.show()
