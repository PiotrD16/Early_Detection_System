from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from preprocessing.dsp_pipeline import (
    ar_prewhitening,
    compute_kurtogram_band,
    compute_squared_envelope_and_ses,
    find_optimal_band_from_reference,
)
from przygotowanie_danych.nasa_bearing_prep import PATHDIR_TEST2

FS = 20_000

def main():
    files = sorted([f for f in PATHDIR_TEST2.iterdir() if not f.name.startswith(".")])
    sig = pd.read_csv(files[710], sep="\t", header=None)[0].to_numpy(dtype=np.float64)
    validation_signals = [
        pd.read_csv(file, sep="\t", header=None, usecols=[0]).iloc[:, 0].to_numpy(
            dtype=np.float32
        )
        for file in files[350:600:10]
    ]

    # 1. Prewhitening AR
    sig_ar = ar_prewhitening(sig, order=20)

    # 2. Pasmo wspólne wyznaczone wyłącznie na próbkach walidacyjnych
    f_low, f_high = find_optimal_band_from_reference(validation_signals, fs=FS)
    _, kurtogram_2d = compute_kurtogram_band(sig_ar, fs=FS)
    fc = (f_low + f_high) / 2.0
    print(f"Wspólne pasmo rezonansowe z Val: [{f_low:.1f}, {f_high:.1f}] Hz")

    # 3. Kwadrat obwiedni Hilberta + decymacja + widmo SES
    envelope_dec, ses_freqs, ses_amps = compute_squared_envelope_and_ses(
        sig_ar, fs=FS, f_low=f_low, f_high=f_high, decimation_factor=10, max_ses_freq=600.0
    )

    # Wizualizacja 3 etapów
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), dpi=150)

    axes[0].plot(np.arange(2000) / FS, sig_ar[:2000], color="royalblue", lw=0.8)
    axes[0].set_title("1. Sygnał po filtracji AR (usunięte składowe okresowe wału)")
    axes[0].set_xlabel("Czas [s]")
    axes[0].set_ylabel("Przyspieszenie [g]")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    kurtogram_log = np.log1p(np.maximum(kurtogram_2d, 0))
    im = axes[1].imshow(kurtogram_log, aspect="auto", origin="lower", cmap="viridis", extent=[0, FS / 2, 0, 5])
    axes[1].axvline(fc, color="red", linestyle="--", label=f"Wybrane pasmo fc={fc:.0f} Hz")
    axes[1].set_title("2. Mapa Kurtozy Widmowej (Kurtogram)")
    axes[1].set_xlabel("Częstotliwość [Hz]")
    axes[1].set_ylabel("Poziom skali okna")
    axes[1].legend()
    fig.colorbar(im, ax=axes[1], label="log1p kurtozy widmowej")

    axes[2].plot(
        ses_freqs,
        np.log10(ses_amps + 1e-10),
        color="black",
        lw=1.0,
        label="Widmo SES",
    )
    axes[2].axvline(236.4, color="crimson", linestyle="--", lw=1.5, label="Teoretyczne BPFO (236.4 Hz)")
    axes[2].set_title("3. Widmo Kwadratu Obwiedni (SES) po decymacji")
    axes[2].set_xlabel("Częstotliwość [Hz]")
    axes[2].set_ylabel("log10 amplitudy SES [g²]")
    axes[2].legend()
    axes[2].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()