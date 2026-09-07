import torch
import numpy as np
import pandas as pd
import joblib

import matplotlib.pyplot as plt

from scipy.fft import fft, fftfreq
from pathlib import Path
fs = 20000
N = 2048
fault_frequencies = {
    "BPFO (Bieżnia zewn.)": 236.4,
    "BPFI (Bieżnia wewn.)": 296.9,
    "BSF (Element toczny)": 139.9,
    "FTF (Koszyk)": 14.7
}

# Model and scaler
model = torch.jit.load("model_autoencoder.pt", map_location='cpu')
model.eval()
scaler = joblib.load('scaler.gz')

# Get the last file in the dataset
try:
    BASE_DIR = Path(__file__).resolve().parent
    pathdir = BASE_DIR.parent.parent / "datasets" / "Nasa_Bearing" / "1st_test" / "1st_test"
    last_file = sorted([f for f in pathdir.iterdir() if f.is_file()])[-1]
except Exception as e:
    print(f"Error accessing the dataset directory: {e}")
    exit(1)

# Preprocessing for that file
df = pd.read_csv(last_file, sep="\t", header=None)
signal = df[4].values[:N]
window = signal - np.mean(signal)
y = fft(window)
input_fft = (2.0 / N) * np.abs(y[0:N//2])

# Inference
input_scaled = scaler.transform(input_fft.reshape(1, -1))
input_tensor = torch.tensor(input_scaled, dtype=torch.float32)
with torch.no_grad():
    reconstructed_scaled = model(input_tensor)

# Return to original scale
reconstructed_fft = scaler.inverse_transform(reconstructed_scaled.numpy())[0]

# Error for every scale
residual = np.abs(input_fft - reconstructed_fft)

# Visualisation
freqs = fftfreq(N, 1/fs)[:N//2]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

# Plot 1: Comparision
ax1.plot(freqs, input_fft, label='Sygnał z sensora (Awaria)', alpha=0.7, color='red')
ax1.plot(freqs, reconstructed_fft, label='Rekonstrukcja sieci (Jak powinno być)', alpha=0.7, color='green')
ax1.set_title(f"XAI: Porównanie widma - Plik: {last_file.name}")
ax1.legend()

# Plot 2: Where the network made a mistake?
ax2.fill_between(freqs, residual, color='orange', alpha=0.5, label='Błąd (Lokalizacja anomalii)')
ax2.set_ylabel("Amplituda błędu")
ax2.set_xlabel("Częstotliwość [Hz]")

# Marking theoretical fault frequencies
for name, f in fault_frequencies.items():
    ax2.axvline(x=f, color='black', linestyle='--', alpha=0.5)
    ax2.text(f, np.max(residual)*0.8, name, rotation=90, verticalalignment='center')

plt.xlim(0, 1000) # We limit it to 1000Hz as it contains the most critical data.
plt.legend()
plt.tight_layout()
plt.show()

# The biggest anomaly frequency
max_err_idx = np.argmax(residual)
print(f"Największa anomalia wykryta przy częstotliwości: {freqs[max_err_idx]:.2f} Hz")