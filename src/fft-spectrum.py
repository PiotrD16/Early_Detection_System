import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.fft import fft, fftfreq
from pathlib import Path

fs = 20000  # czestotliwosc probkowania
N = 2048    # rozmiar okna

BASE_DIR = Path(__file__).resolve().parent
file_path = BASE_DIR.parent / "datasets" / "Nasa_Bearing" / "1st_test" / "1st_test" / "2003.10.22.12.06.24"

def process_file(filepath):
    df = pd.read_csv(filepath, sep="\t", header=None)
    signal = df[0].values
    windows = signal[:20480].reshape(-1, N)

    results_fft = []

    for window in windows:

        window_centered = window - np.mean(window)
        
        y = fft(window_centered)
        x = fftfreq(N, 1/fs)[:N//2]
        amplitudes = (2.0 / N) * np.abs(y[0:N//2])

        results_fft.append(amplitudes)
    return x, results_fft

if(os.path.exists(file_path)):
    freqs, spectra = process_file(file_path)

    plt.figure(figsize=[10,4])
    plt.plot(freqs, spectra[9])
    plt.title("Widmo FFT: Częstotliwości i widma dla 1-go okna")
    plt.xlabel("Częstotliwość [Hz]")
    plt.ylabel("Amplituda")
    plt.grid(True)
    plt.show()
else:
    print(f"Couldn't find a file: {file_path}")