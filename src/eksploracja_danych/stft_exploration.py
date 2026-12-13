import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import spectrogram
from scipy.signal import detrend
from matplotlib.colors import LogNorm
import sys
from przygotowanie_danych.nasa_bearing_prep import PATHDIR_TEST2

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

Fs = 20_000


def _positive_lognorm(values):
    positive = values[values > 0]
    if not positive.size:
        raise ValueError("LogNorm wymaga co najmniej jednej wartości dodatniej.")
    return LogNorm(
        vmin=max(float(np.min(positive)), 1e-12),
        vmax=max(float(np.max(positive)), 1e-11),
    )


def compute_stft_image(signal:np.ndarray, nperseg: int = 256, noverlap: int = 128):
    signal = detrend(signal, type="linear")
    f, t, Sxx = spectrogram(x=signal, fs=Fs, nperseg=nperseg, noverlap=noverlap, window='hann')

    freq_mask = f <= 5000
    f_sub = f[freq_mask]
    Sxx_sub = Sxx[freq_mask, :]
    return [f_sub, t, Sxx_sub]

def main():
    files = sorted([f for f in PATHDIR_TEST2.iterdir() if not f.name.startswith(".")])

    idx_zdrowy, idx_uszkodzony = 50, 710

    sig_zdrowy = pd.read_csv(files[idx_zdrowy], sep='\t', header=None)[0].to_numpy()
    sig_uszkodzony = pd.read_csv(files[idx_uszkodzony], sep='\t', header=None)[0].to_numpy()

    f_h, t_h, img_healthy = compute_stft_image(sig_zdrowy)
    f_d, t_d, img_damaged = compute_stft_image(sig_uszkodzony)

    print(f"Wymiary pojedynczego obrazu spektrogramu 2D: {img_healthy.shape} (Częstotliwość x Czas)")

    # Rysujemy porównanie dwóch obrazów
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), sharey=True)

    # 1. Obraz Zdrowy
    im1 = ax1.pcolormesh(
        t_h, f_h, img_healthy, shading="gouraud", cmap="inferno",
        norm=_positive_lognorm(img_healthy),
    )
    ax1.set_title(f"Stan Zdrowy (Plik {idx_zdrowy}) - Brak uderzeń", fontsize=12, fontweight="bold",)
    ax1.set_xlabel("Czas [s]", fontsize=11)
    ax1.set_ylabel("Częstotliwość [Hz]", fontsize=11)
    fig.colorbar(im1, ax=ax1, label="Gęstość widmowa mocy (PSD) [g²/Hz]")

    # 2. Obraz Uszkodzony
    im2 = ax2.pcolormesh(
        t_d, f_d, img_damaged, shading="gouraud", cmap="inferno",
        norm=_positive_lognorm(img_damaged),
    )
    ax2.set_title(f"Stan Uszkodzony (Plik {idx_uszkodzony}) - Widoczne uderzenia w czasie!",fontsize=12,fontweight="bold",)
    ax2.set_xlabel("Czas [s]", fontsize=11)
    fig.colorbar(im2, ax=ax2, label="Gęstość widmowa mocy (PSD) [g²/Hz]")

    plt.suptitle("Krótkoczasowa Transformata Fouriera (STFT) - Porównanie Obrazów 2D pod Sieć CNN", fontsize=14, fontweight="bold", y=0.98,
    )
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()