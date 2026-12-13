from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from scipy.fft import rfft, rfftfreq
from scipy.signal import detrend, get_window, spectrogram

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from przygotowanie_danych.nasa_bearing_prep import PATHDIR_TEST2

Fs = 20_000  # Próbkowanie NASA


def _positive_lognorm(values):
    positive = values[values > 0]
    if not positive.size:
        raise ValueError("LogNorm wymaga co najmniej jednej wartości dodatniej.")
    return LogNorm(
        vmin=max(float(np.min(positive)), 1e-12),
        vmax=max(float(np.max(positive)), 1e-11),
    )


def plot_dsp_comparison():
    files = sorted(
        [f for f in PATHDIR_TEST2.iterdir() if not f.name.startswith(".")]
    )
    # Wybieramy plik z wyraźnymi uderzeniami uszkodzenia bieżni (plik 700)
    target_file = files[700]

    raw_df = pd.read_csv(target_file, sep="\t", header=None)
    full_signal = detrend(
        raw_df[0].to_numpy(dtype=np.float64), type="linear"
    )

    # KLUCZ: Bierzemy krótki wycinek 0.15 sekundy (3000 próbek), żeby widzieć pojedyncze fale i uderzenia!
    num_samples = 3000
    signal = full_signal[:num_samples]
    time_axis = np.arange(num_samples) / Fs

    # 1. Obliczenie FFT (rfft) dla tego wycinka
    window = get_window("hann", len(signal))
    fft_amps = np.abs(rfft(window * signal)) * (2 / window.sum())
    fft_freqs = rfftfreq(len(signal), d=1 / Fs)

    # 2. Obliczenie STFT (małe okno nperseg=64 z dużą zakładką pod wysoką rozdzielczość czasu)
    f_stft, t_stft, Sxx = spectrogram(
        signal, fs=Fs, window="hann", nperseg=128, noverlap=112
    )
    mask = f_stft <= 5000
    f_stft = f_stft[mask]
    psd = Sxx[mask, :]

    # ==========================================
    # TWORZENIE RYSUNKU (3 zsynchronizowane panele)
    # ==========================================
    fig = plt.figure(figsize=(12, 9), dpi=150)
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.2], hspace=0.35)

    # PANEL 1: Dziedzina czasu (Widzimy KIEDY, brak informacji o Hz)
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(time_axis, signal, color="royalblue", lw=1.2)
    ax1.set_title(
        "Wykres amplitudy w dziedzinie czasu",
        fontsize=10,
        fontweight="bold",
    )
    ax1.set_ylabel("Przyspieszenie [g]", fontsize=10)
    ax1.set_xlabel("Czas [s]", fontsize=10)
    ax1.set_xlim([0, time_axis[-1]])
    ax1.grid(True, linestyle="--", alpha=0.5)

    # PANEL 2: Dziedzina częstotliwości FFT (Widzimy JAKIE CZĘSTOTLIWOŚCI, utrata osi czasu)
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(fft_freqs, fft_amps, color="crimson", lw=1.0)
    ax2.set_title(
        "Wykres amplitudy od częstotliwośi po zastosowaniu FFT",
        fontsize=10,
        fontweight="bold",
    )
    ax2.set_xlabel("Częstotliwość [Hz]", fontsize=10)
    ax2.set_ylabel("Amplituda [g]", fontsize=10)
    ax2.set_xlim([0, 5000])
    ax2.set_yscale("log")
    ax2.grid(True, linestyle="--", alpha=0.5)

    # PANEL 3: Dziedzina Czasowo-Częstotliwościowa STFT (Łączy oba światy!)
    ax3 = fig.add_subplot(gs[2], sharex=ax1)  # Oś X zsynchronizowana z panelem 1!
    im = ax3.pcolormesh(
        t_stft,
        f_stft,
        psd,
        shading="gouraud",
        cmap="inferno",
        norm=_positive_lognorm(psd),
    )
    ax3.set_title(
        "Wykres częstotliwości od czasu po zastosowaniu Dyskretnej STFT",
        fontsize=10,
        fontweight="bold",
    )
    ax3.set_xlabel("Czas [s]", fontsize=10)
    ax3.set_ylabel("Częstotliwość [Hz]", fontsize=10)
    ax3.set_xlim([0, time_axis[-1]])

    # Colorbar pod STFT
    cbar = fig.colorbar(im, ax=ax3, orientation="horizontal", pad=0.25, aspect=40)
    cbar.set_label("Gęstość widmowa mocy (PSD) [g²/Hz]", fontsize=9)

    plt.suptitle(
        "Porównanie metod przedstawienia sygnałów z czujników dla łożyska z uszkodzonej bieżni",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    output_dir = SRC_DIR.parent / "wykresy"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "porownanie_czas_fft_stft.png"

    # Zapis w 300 DPI pod LaTeX / Word:
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f" -> Wykres został pomyślnie zapisany do: {output_path}")

    plt.show()


if __name__ == "__main__":
    plot_dsp_comparison()