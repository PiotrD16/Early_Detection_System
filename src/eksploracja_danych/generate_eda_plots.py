from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from przygotowanie_danych.mafaulda_prep import get_mafaulda_representations
from przygotowanie_danych.nasa_bearing_prep import get_nasa_representations
from przygotowanie_danych.paderborn_prep import get_paderborn_representations

OUTPUT_DIR = SRC_DIR.parent / "wykresy"
OUTPUT_DIR.mkdir(exist_ok=True)
CHANNEL_FEATURES = (
    "RMS",
    "Kurtosis",
    "Skewness",
    "Crest_Factor",
    "Margin_Factor",
    "Shape_Factor",
    "Freq_Centroid",
    "Freq_RMS",
)


def _combined_features(representations, columns):
    features = np.concatenate(
        [representations["features"][part][0] for part in ("train", "val", "test")]
    )
    labels = np.concatenate(
        (
            np.zeros(len(representations["features"]["train"][0]), dtype=np.int64),
            representations["features"]["val"][3],
            representations["features"]["test"][4],
        )
    )
    return pd.DataFrame(features, columns=columns), labels


def generate_nasa_plots():
    print("Generowanie wykresów DSP dla NASA Bearing...")
    reps = get_nasa_representations(no_test=2, bearing="B1")
    columns = [f"B1_{name}" for name in CHANNEL_FEATURES] + [
        "B1_BPFO_Energy",
        "B1_BPFI_Energy",
    ]
    frame, _ = _combined_features(reps, columns)
    stft = reps["stft"][0][0][0]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=180)
    image = axes[0].imshow(stft, aspect="auto", origin="lower", cmap="viridis")
    axes[0].set_title("Znormalizowany spektrogram STFT")
    axes[0].set_xlabel("Klatka czasowa")
    axes[0].set_ylabel("Indeks częstotliwości")
    fig.colorbar(image, ax=axes[0], label="Znormalizowana moc logarytmiczna")
    axes[1].plot(frame.index, frame["B1_RMS"], color="royalblue")
    axes[1].set_title("RMS sygnału po filtracji")
    axes[1].set_xlabel("Próbka")
    axes[1].set_ylabel("Wartość standaryzowana")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "eda_nasa_dsp.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def generate_mafaulda_plots():
    print("Generowanie wykresów DSP dla MAFAULDA...")
    reps = get_mafaulda_representations()
    columns = ["Rotation_Frequency"] + [
        f"{axis}_{feature}"
        for axis in (
            "Underhang_Axial",
            "Underhang_Radial",
            "Underhang_Tangential",
        )
        for feature in CHANNEL_FEATURES
    ]
    frame, labels = _combined_features(reps, columns)
    frame["Is_Anomaly"] = labels
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=180)
    sns.boxplot(data=frame, x="Is_Anomaly", y="Underhang_Axial_RMS", ax=axes[0])
    sns.boxplot(data=frame, x="Is_Anomaly", y="Underhang_Radial_Freq_Centroid", ax=axes[1])
    axes[0].set_xlabel("Usterka (0 = zdrowe, 1 = anomalia)")
    axes[1].set_xlabel("Usterka (0 = zdrowe, 1 = anomalia)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "eda_mafaulda_dsp.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def generate_paderborn_plots():
    print("Generowanie wykresów DSP dla Paderborn...")
    reps = get_paderborn_representations()
    columns = [f"Vibration_{name}" for name in CHANNEL_FEATURES] + [
        "Vibration_BPFO_Energy",
        "Vibration_BPFI_Energy",
    ]
    frame, labels = _combined_features(reps, columns)
    frame["Is_Anomaly"] = labels
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=180)
    sns.boxplot(data=frame, x="Is_Anomaly", y="Vibration_RMS", ax=axes[0])
    sns.boxplot(data=frame, x="Is_Anomaly", y="Vibration_BPFO_Energy", ax=axes[1])
    axes[0].set_xlabel("Usterka (0 = zdrowe, 1 = anomalia)")
    axes[1].set_xlabel("Usterka (0 = zdrowe, 1 = anomalia)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "eda_paderborn_dsp.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    generate_nasa_plots()
    generate_mafaulda_plots()
    generate_paderborn_plots()
