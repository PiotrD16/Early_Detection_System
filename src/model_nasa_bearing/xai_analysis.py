import torch
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from scipy.fft import fft
from config import N, DEVICE, MODEL_PATH, SCALER_PATH

def main():
    # Teoretyczne częstotliwości dla łożysk Rexnord ZA-2115 przy 2000 RPM
    fault_frequencies = {
        "BPFO (Bieżnia zewn.)": 236.4,
        "BPFI (Bieżnia wewn.)": 296.9,
        "BSF (Element toczny)": 139.9,
        "FTF (Koszyk)": 14.7
    }

    # 1. Ładowanie modelu i skalera
    print("Ładowanie modelu 1D CNN i skalera...")
    with MODEL_PATH.open("rb") as model_file:
        model = torch.jit.load(model_file, map_location="cpu")
    model.eval()
    scaler = joblib.load(SCALER_PATH)

    # 2. Pobranie OSTATNIEGO pliku (stan awaryjny)
    from pathlib import Path
    BASE_DIR = Path(__file__).resolve().parent
    pathdir = BASE_DIR.parent.parent / "datasets" / "Nasa_Bearing" / "1st_test" / "1st_test"
    last_file = sorted([f for f in pathdir.iterdir() if f.is_file()])[-1]
    print(f"Analizuję plik awaryjny: {last_file.name}")

    # 3. Preprocessing (Bearing 3 - kolumna 4)
    df = pd.read_csv(last_file, sep="\t", header=None)
    signal_window = df[4].values[:N] # 2048 punktów
    window_centered = signal_window - np.mean(signal_window)
    y = fft(window_centered)
    input_fft = (2.0 / N) * np.abs(y[:N//2]) # 1024 punkty widma

    # 4. Inferencja
    input_scaled = scaler.transform(input_fft.reshape(1, -1))
    input_tensor = torch.tensor(input_scaled, dtype=torch.float32)
    
    with torch.no_grad():
        reconstructed_scaled = model(input_tensor)

    # Powrót do oryginalnej skali
    reconstructed_fft = scaler.inverse_transform(reconstructed_scaled.cpu().numpy())[0]

    # 5. Obliczenie błędu (Rezyduum / XAI)
    residual = np.abs(input_fft - reconstructed_fft)

    # 6. Wizualizacja XAI
    fs = 20000
    freqs = np.linspace(0, fs / 2, N // 2)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    # Wykres 1: Porównanie widma
    ax1.plot(freqs, input_fft, label='Sygnał z sensora (Awaria)', alpha=0.7, color='red')
    ax1.plot(freqs, reconstructed_fft, label='Rekonstrukcja sieci 1D CNN', alpha=0.7, color='green')
    ax1.set_title(f"XAI (1D CNN): Analiza widmowa - Plik: {last_file.name}")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Wykres 2: Lokalizacja błędu (Gdzie sieć się pomyliła)
    ax2.fill_between(freqs, residual, color='orange', alpha=0.6, label='Błąd rekonstrukcji (Rezyduum)')
    ax2.set_ylabel("Amplituda błędu")
    ax2.set_xlabel("Częstotliwość [Hz]")
    ax2.grid(True, alpha=0.3)

    # Zaznaczanie teoretycznych częstotliwości awarii
    for name, f in fault_frequencies.items():
        ax2.axvline(x=f, color='black', linestyle='--', alpha=0.7)
        ax2.text(f, np.max(residual) * 0.7, f"  {name} ({f}Hz)", rotation=90, verticalalignment='center', fontsize=9)

    plt.xlim(0, 1000) # Skupiamy się na paśmie 0-1000 Hz, gdzie leżą uszkodzenia łożysk
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Wskazanie największej anomalii w paśmie do 1000 Hz
    idx_1000hz = int(1000 / (fs / N))
    max_err_idx = np.argmax(residual[:idx_1000hz])
    print(f"Największa anomalia w paśmie 0-1000 Hz wykryta przy: {freqs[max_err_idx]:.2f} Hz")

if __name__ == "__main__":
    main()