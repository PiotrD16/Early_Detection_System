from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
from przygotowanie_danych.nasa_bearing_prep import get_nasa_representations

data = get_nasa_representations(no_test=2, bearing="B1")
features = data["features"]
names = [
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
]
frame = pd.DataFrame(
    np.concatenate((features[0], features[1], features[2])),
    columns=[f"B1_{name}" for name in names],
)

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, name in zip(axes.flat, ("RMS", "Kurtosis", "Freq_Centroid")):
    ax.plot(frame.index, frame[f"B1_{name}"])
    ax.set_title(f"{name} z sygnału po filtracji")
    ax.set_xlabel("Próbka chronologiczna")
    ax.grid(True, alpha=0.4)

spectrogram = data["stft"][0][0][0]
image = axes.flat[3].imshow(
    spectrogram, aspect="auto", origin="lower", cmap="viridis"
)
axes.flat[3].set_title("Znormalizowany spektrogram STFT")
axes.flat[3].set_xlabel("Klatka czasowa")
axes.flat[3].set_ylabel("Indeks częstotliwości")
fig.colorbar(image, ax=axes.flat[3], label="Znormalizowana moc logarytmiczna")
plt.tight_layout()
plt.show()

numeric = frame.select_dtypes(include="number").corr()
sns.heatmap(numeric, vmin=-1, vmax=1, cmap="Blues")
plt.tight_layout()
plt.show()
