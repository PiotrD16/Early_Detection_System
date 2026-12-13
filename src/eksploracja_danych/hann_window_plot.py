from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import detrend, get_window

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from przygotowanie_danych.nasa_bearing_prep import PATHDIR_TEST2

Fs = 20_000  # Próbkowanie NASA


def plot_hann_comparison():
    files = sorted(
        [f for f in PATHDIR_TEST2.iterdir() if not f.name.startswith(".")]
    )
    target_file = files[700]  # Przykładowy plik z NASA

    raw_df = pd.read_csv(target_file, sep="\t", header=None)
    full_signal = detrend(raw_df[0].to_numpy(dtype=np.float64), type="linear")

    # Wycinek 0.1 sekundy (2000 próbek) dla dobrej widoczności brzegów
    num_samples = 2000
    signal = full_signal[:num_samples]
    time_axis = np.arange(num_samples) / Fs

    # 1. Generowanie okna Hanna i przemnożenie sygnału
    hann_window = get_window("hann", len(signal))
    windowed_signal = signal * hann_window

    # Skalowanie kształtu okna do amplitudy sygnału (tylko do wizualizacji na wykresie)
    max_amp = np.max(np.abs(signal))
    window_envelope = hann_window * max_amp

    # ==========================================
    # 2. RYSOWANIE WYKRESÓW
    # ==========================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, sharey=True, dpi=300)

    # Wykres 1: Sygnał przed oknem Hanna (prostokątne ucięcie na brzegach)
    ax1.plot(time_axis, signal, color="royalblue", lw=0.9, label="Sygnał przed oknem")
    ax1.set_title(
        "Sygnał przed zastosowaniem okna Hanna",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_ylabel("Przyspieszenie [g]", fontsize=10)
    ax1.set_xlabel("Czas [s]", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right")

    # Wykres 2: Sygnał po zastosowaniu okna Hanna
    ax2.plot(
        time_axis,
        windowed_signal,
        color="forestgreen",
        lw=0.9,
        label="Sygnał po oknie Hanna",
    )

    ax2.set_title(
        "Sygnał po zastosowanie okna Hanna",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("Czas [s]", fontsize=10)
    ax2.set_ylabel("Przyspieszenie [g]", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right")

    plt.suptitle(
        "Zastosowanie funkcji okna Hanna",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Zapis do PNG
    output_dir = SRC_DIR.parent / "wykresy"
    output_dir.mkdir(exist_ok=True)
    save_path = output_dir / "okno_hanna.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f" -> Zapisano wykres do: {save_path}")

    plt.show()


if __name__ == "__main__":
    plot_hann_comparison()