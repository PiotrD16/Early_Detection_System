from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import detrend, hilbert

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from przygotowanie_danych.nasa_bearing_prep import PATHDIR_TEST2

Fs = 20_000  # Próbkowanie NASA


def plot_envelope_comparison():
    files = sorted(
        [f for f in PATHDIR_TEST2.iterdir() if not f.name.startswith(".")]
    )
    target_file = files[700]  # Plik z rozwiniętą wadą

    raw_df = pd.read_csv(target_file, sep="\t", header=None)
    full_signal = detrend(raw_df[0].to_numpy(dtype=np.float64), type="linear")

    # Bierzemy wycinek 0.1 sekundy (2000 próbek), aby dokładnie zobaczyć kształt oscylacji
    num_samples = 2000
    signal = full_signal[:num_samples]
    time_axis = np.arange(num_samples) / Fs

    # 1. Transformata Hilberta i moduł (Obwiednia amplitudowa)
    analytic_signal = hilbert(signal)
    envelope = np.abs(analytic_signal)

    # ==========================================
    # 2. RYSOWANIE WYKRESÓW
    # ==========================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, dpi=300)

    # Wykres 1: Surowy sygnał w dziedzinie czasu
    ax1.plot(time_axis, signal, color="royalblue", lw=0.9, label="Sygnał surowy")
    ax1.set_title(
        "Sygnał przed demodulacją",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_ylabel("Przyspieszenie [g]", fontsize=10)
    ax1.set_xlabel("Czas [s]", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right")

    # Wykres 2: Wyekstrahowana obwiednia Hilberta
    ax2.plot(
        time_axis,
        envelope,
        color="crimson",
        lw=1.2,
        label="Obwiednia Hilberta |z(t)|",
    )
    ax2.set_title(
        "Sygnał po zastosowaniu Transformaty Hilberta",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("Czas [s]", fontsize=10)
    ax2.set_ylabel("Amplituda obwiedni [g]", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right")

    plt.suptitle(
        "Demodulacja wibroakustyczna — Ekstrakcja obwiedni Transformatą Hilberta",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Zapis do PNG pod pracę
    output_dir = SRC_DIR.parent / "wykresy"
    output_dir.mkdir(exist_ok=True)
    save_path = output_dir / "obwiednia_hilberta.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f" -> Zapisano wykres do: {save_path}")

    plt.show()


if __name__ == "__main__":
    plot_envelope_comparison()