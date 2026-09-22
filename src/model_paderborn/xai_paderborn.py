import torch
import joblib
import numpy as np
import matplotlib.pyplot as plt
from paderborn_config import PADERBORN_ROOT, DEVICE, MODEL_PATH, SCALER_PATH, N, FS
from preprocess_paderborn import process_paderborn_mat

def main():
    print("Ładowanie modelu i skalera do XAI (Paderborn)...")
    
    # Bezpieczne ładowanie modelu
    with MODEL_PATH.open("rb") as model_file:
        model = torch.jit.load(model_file, map_location=DEVICE)
    model.eval()
    
    scaler = joblib.load(SCALER_PATH)

    # Szukamy pliku z uszkodzeniem (np. folder KA01)
    fault_dir = PADERBORN_ROOT / "KA01"
    if not fault_dir.exists():
        fault_dirs = [d for d in PADERBORN_ROOT.iterdir() if d.is_dir() and d.name.startswith("KA")]
        fault_dir = fault_dirs[0] if fault_dirs else PADERBORN_ROOT

    files = sorted([f for f in fault_dir.glob("**/*.mat") if f.is_file()])
    if not files:
        print("BŁĄD: Nie znaleziono plików z uszkodzeniami do analizy XAI!")
        return

    sample_file = files[-1] # Bierzemy plik z końca
    print(f"Analizuję plik XAI: {sample_file.name}")

    # Przetwarzanie pliku (pobieramy pierwsze okno)
    spectra = process_paderborn_mat(sample_file)
    if spectra is None or len(spectra) == 0:
        print("Nie udało się przetworzyć pliku.")
        return

    input_fft = spectra[0] # Bierzemy pierwsze okno widma (1024 punkty)

    # Inferencja
    input_scaled = scaler.transform(input_fft.reshape(1, -1))
    input_tensor = torch.tensor(input_scaled, dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        reconstructed_scaled = model(input_tensor)

    reconstructed_fft = scaler.inverse_transform(reconstructed_scaled.cpu().numpy())[0]

    # Obliczenie rezyduów (błędu XAI)
    residual = np.abs(input_fft - reconstructed_fft)

    # Częstotliwości dla osi X (Paderborn ma próbkowanie 64 kHz, więc Nyquist to 32 kHz)
    freqs = np.linspace(0, FS / 2, N // 2)

    # Wizualizacja
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    # Wykres 1: Widmo wejściowe vs rekonstrukcja
    ax1.plot(freqs, input_fft, label='Sygnał uszkodzony (Paderborn)', alpha=0.7, color='red')
    ax1.plot(freqs, reconstructed_fft, label='Rekonstrukcja sieci (Stan Normalny)', alpha=0.7, color='green')
    ax1.set_title(f"XAI (Paderborn): Analiza widmowa - Plik: {sample_file.name}")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Wykres 2: Błąd rekonstrukcji (Rezydua)
    ax2.fill_between(freqs, residual, color='orange', alpha=0.6, label='Błąd rekonstrukcji (Anomalia)')
    ax2.set_ylabel("Amplituda błędu")
    ax2.set_xlabel("Częstotliwość [Hz]")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.xlim(0, 5000) # Paderborn ma bogate pasmo, skupmy się na niższych częstotliwościach do 5 kHz
    plt.tight_layout()
    plt.show()

    max_err_idx = np.argmax(residual)
    print(f"Największa anomalia w pliku Paderborn wykryta przy częstotliwości: {freqs[max_err_idx]:.2f} Hz")

if __name__ == "__main__":
    main()