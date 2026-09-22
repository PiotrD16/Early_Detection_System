import torch
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from pathlib import Path

# --- KONFIGURACJA MAFAULDA ---
FS = 50000
N = 2048

BASE_DIR = Path(__file__).resolve().parent
MAFAULDA_ROOT = BASE_DIR.parent.parent / "datasets" / "MaFaulDa" / "mafaulda"
MODEL_PATH = BASE_DIR / "best_model_mafaulda.pt"
SCALER_PATH = BASE_DIR / "scaler_mafaulda.gz"

# 1. Ładowanie modelu i skalera
print("Ładowanie modelu 1D CNN i skalera dla MaFaulDa...")
with MODEL_PATH.open("rb") as model_file:
    model = torch.jit.load(model_file, map_location="cpu")
model.eval()
scaler = joblib.load(SCALER_PATH)

# 2. Wybieramy folder z uszkodzeniem (np. underhang -> ball_fault)
fault_dir = MAFAULDA_ROOT / "underhang" / "ball_fault"
if not fault_dir.exists():
    # Fallback, gdyby ścieżka była inna
    fault_dir = MAFAULDA_ROOT / "underhang"

# Pobieramy pierwszy lepszy plik z uszkodzeniem
fault_files = sorted([f for f in fault_dir.glob("**/*.csv") if f.is_file()])
if not fault_files:
    print("BŁĄD: Nie znaleziono plików z uszkodzeniami!")
    exit(1)

sample_fault_file = fault_files[-1] # Bierzemy plik z końca (np. z dużym obciążeniem 35g)
print(f"Analizuję plik z uszkodzeniem: {sample_fault_file.name}")

# 3. Preprocessing (Wczytujemy i robimy FFT dla jednego okna)
df = pd.read_csv(sample_fault_file, header=None)
signal = df[1].values[:N] # Kolumna 2 (indeks 1) - akcelerometr radialny
window_centered = signal - np.mean(signal)
y = fft(window_centered)
input_fft = (2.0 / N) * np.abs(y[:N//2]) # 1024 punkty widma

# 4. Inferencja
input_scaled = scaler.transform(input_fft.reshape(1, -1))
input_tensor = torch.tensor(input_scaled, dtype=torch.float32)

with torch.no_grad():
    reconstructed_scaled = model(input_tensor)

# Powrót do oryginalnej skali
reconstructed_fft = scaler.inverse_transform(reconstructed_scaled.numpy())[0]

# 5. XAI: Obliczenie błędu (Rezyduum)
residual = np.abs(input_fft - reconstructed_fft)

# 6. Wizualizajca
freqs = fftfreq(N, 1/FS)[:N//2]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

# Wykres 1: Porównanie widma
ax1.plot(freqs, input_fft, label='Sygnał uszkodzony (MaFaulDa)', alpha=0.7, color='red')
ax1.plot(freqs, reconstructed_fft, label='Rekonstrukcja sieci (Stan Normalny)', alpha=0.7, color='green')
ax1.set_title(f"XAI (MaFaulDa): Analiza widmowa - Plik: {sample_fault_file.name}")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Wykres 2: Lokalizacja błędu (Rezydua)
ax2.fill_between(freqs, residual, color='orange', alpha=0.6, label='Błąd rekonstrukcji (Anomalia)')
ax2.set_ylabel("Amplituda błędu")
ax2.set_xlabel("Częstotliwość [Hz]")
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.xlim(0, 10000) # MaFaulDa ma wyższe pasmo (do 25 kHz, tu patrzymy do 10 kHz)
plt.tight_layout()
plt.show()

# Wskazanie największej anomalii w paśmie
max_err_idx = np.argmax(residual)
print(f"Największa anomalia w pliku wykryta przy częstotliwości: {freqs[max_err_idx]:.2f} Hz")