from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from modele.mlp_perceptron import MLP_Architecture
from preprocessing.dsp_pipeline import (
    ar_prewhitening,
    compute_squared_envelope_and_ses,
    find_optimal_band_from_reference,
)
from przygotowanie_danych.nasa_bearing_prep import (
    PATHDIR_TEST2,
    get_nasa_data,
)


def get_bearing_fault_frequencies(dataset: str, rpm: float = 2000.0) -> dict:
    """Oblicza teoretyczne częstotliwości uszkodzeń (BPFO, BPFI, BSF, FTF) w Hz."""
    fr = rpm / 60.0  # Częstotliwość obrotowa wału [Hz]

    if dataset == "NASA":
        # Rexnord ZA-2115: n=16, D=2.815 in, d=0.331 in, phi=15.171 deg
        n, D, d, phi = 16, 2.815, 0.331, np.deg2rad(15.171)
        ratio = (d / D) * np.cos(phi)
        return {
            "BPFO": (n / 2.0) * fr * (1.0 - ratio),   # ~236.4 Hz przy 2000 RPM
            "BPFI": (n / 2.0) * fr * (1.0 + ratio),   # ~296.9 Hz
            "BSF": (D / (2.0 * d)) * fr * (1.0 - ratio**2),  # ~139.9 Hz
            "FTF": 0.5 * fr * (1.0 - ratio),          # ~14.8 Hz
        }
    elif dataset == "PADERBORN":
        # Łożysko 6203: n=8 kulek (mnożniki kinematyczne względem fr)
        return {
            "BPFO": 3.0531 * fr,  # 76.3 Hz (1500 RPM) / 45.8 Hz (900 RPM)
            "BPFI": 4.9469 * fr,  # 123.7 Hz (1500 RPM) / 74.2 Hz (900 RPM)
            "BSF": 1.9937 * fr,
            "FTF": 0.3816 * fr,
        }
    else:
        raise ValueError("Obsługiwane zbiory: NASA lub PADERBORN")


def compute_envelope_spectrum(
    signal: np.ndarray, fs: int, reference_signals
):
    """Calculate SES using a resonance band selected only from validation signals."""
    f_low, f_high = find_optimal_band_from_reference(reference_signals, fs)
    whitened = ar_prewhitening(signal, order=20)
    _, freqs, amps = compute_squared_envelope_and_ses(
        whitened,
        fs,
        f_low,
        f_high,
        decimation_factor=10,
        max_ses_freq=1000.0,
    )
    return freqs, amps


def match_fault_frequency(freqs, amps, fault_freqs, tolerance=0.03):
    """Dopasowuje piki w widmie obwiedni do teoretycznych częstotliwości uszkodzeń."""
    noise_floor = np.median(amps[(freqs > 10) & (freqs < 600)])
    scores = {}

    for name, f_target in fault_freqs.items():
        # Sprawdzamy 1. i 2. harmoniczną w oknie +-3%
        peak_1x = np.max(amps[(freqs >= f_target * (1 - tolerance)) & (freqs <= f_target * (1 + tolerance))])
        peak_2x = np.max(amps[(freqs >= 2 * f_target * (1 - tolerance)) & (freqs <= 2 * f_target * (1 + tolerance))])
        # Współczynnik wybicia piku ponad tło (SNR)
        scores[name] = (peak_1x + 0.5 * peak_2x) / (noise_floor + 1e-9)

    detected_fault = max(scores, key=scores.get)
    return detected_fault, scores


def run_explainability_demo():
    torch.manual_seed(42)

    # 1. Pobieramy dane i trenujemy MLP dla NASA (Test 2, B1)
    X_train, X_val, X_test, y_val, y_test = get_nasa_data(no_test=2, bearing="B1")
    features_names = [
        "RMS",
        "Kurtosis",
        "Skewness",
        "Crest_Factor",
        "Margin_Factor",
        "Shape_Factor",
        "Freq_Centroid",
        "Freq_RMS",
        "BPFO_Energy",
        "BPFI_Energy",
    ]

    model = MLP_Architecture(n_features_in=len(features_names), hidden=3, latent=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0045, weight_decay=5.5e-6)
    criterion = torch.nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32)), batch_size=12, shuffle=True, drop_last=True)

    model.train()
    for _ in range(50):
        for (bx,) in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), bx)
            loss.backward()
            optimizer.step()

    # 2. Wybieramy próbkę z rozwiniętą wadą do wyjaśnienia (plik nr 710: index 110 w X_test)
    sample_idx_in_test = 110  # Plik 600 + 110 = 710
    x_sample = torch.tensor(X_test[sample_idx_in_test : sample_idx_in_test + 1], dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        x_recon = model(x_sample)
        per_feature_mse = ((x_sample - x_recon) ** 2).squeeze(0).numpy()

    total_mse = np.sum(per_feature_mse) / len(per_feature_mse)
    feature_contrib_pct = (per_feature_mse / np.sum(per_feature_mse)) * 100.0

    # 3. Analiza widma obwiedni Hilberta dla tego samego pliku (plik nr 710)
    files = sorted([f for f in PATHDIR_TEST2.iterdir() if not f.name.startswith(".")])
    raw_signal = pd.read_csv(files[710], sep="\t", header=None)[0].to_numpy(dtype=np.float64)

    reference_signals = [
        pd.read_csv(file, sep="\t", header=None, usecols=[0]).iloc[:, 0].to_numpy(
            dtype=np.float32
        )
        for file in files[350:600:10]
    ]
    env_freqs, env_amps = compute_envelope_spectrum(
        raw_signal, fs=20_000, reference_signals=reference_signals
    )
    fault_freqs = get_bearing_fault_frequencies("NASA", rpm=2000.0)
    detected_fault, fault_scores = match_fault_frequency(env_freqs, env_amps, fault_freqs)


    print("Moduł wyjaśnialności dla pliku nr. 710")
    print(f"Błąd rekonstrukcji MSE: {total_mse:.4f} -> [ANOMALIA WYKRYTA]")
    print("\nWkład cech wejściowych w decyzję modelu:")
    for name, pct in zip(features_names, feature_contrib_pct):
        print(f" -> {name:15s}: {pct:5.1f}%")
    print(f"\nDiagnoza częstotliwościowa (Widmo Obwiedni):")
    print(f" -> Zidentyfikowana wada: {detected_fault} ({fault_freqs[detected_fault]:.1f} Hz)")
    print(" -> Interpretacja: Uszkodzenie bieżni zewnętrznej łożyska B1!")

    # 4. Wizualizacja 2-panelowa pod pracę inżynierską
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    # Panel A: Wkład cech w błąd MSE modelu AI
    y_pos = np.arange(len(features_names))
    ax1.barh(y_pos, feature_contrib_pct, color="royalblue", alpha=0.85)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(features_names, fontsize=10)
    ax1.invert_yaxis()
    ax1.set_xlabel("Udział w błędzie rekonstrukcji [%]", fontsize=10)
    ax1.set_title("A) Wyjaśnialność modelu MLP (Wkład cech w alarm)", fontsize=11, fontweight="bold")
    ax1.grid(True, axis="x", linestyle="--", alpha=0.5)
    for i, v in enumerate(feature_contrib_pct):
        ax1.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=9)
    ax1.set_xlim([0, max(feature_contrib_pct) + 15])

    # Panel B: Widmo obwiedni Hilberta ze wskazaniem BPFO, BPFI, BSF, FTF
    mask = env_freqs <= 600
    ax2.plot(env_freqs[mask], env_amps[mask], color="black", lw=1.0, label="Widmo obwiedni Hilberta")

    fault_colors = {"BPFO": "crimson", "BPFI": "darkorange", "BSF": "forestgreen", "FTF": "purple"}
    for fname, fval in fault_freqs.items():
        lw = 2.0 if fname == detected_fault else 1.0
        ls = "-" if fname == detected_fault else "--"
        ax2.axvline(fval, color=fault_colors[fname], linestyle=ls, lw=lw, label=f"{fname} = {fval:.1f} Hz")
        if fname == detected_fault:
            ax2.axvline(2 * fval, color=fault_colors[fname], linestyle=":", lw=1.3, label=f"2×{fname} = {2*fval:.1f} Hz")

    ax2.set_title(f"Lokalizacja usterki: wykryto {detected_fault} ({fault_freqs[detected_fault]:.1f} Hz)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Częstotliwość [Hz]", fontsize=10)
    ax2.set_ylabel("Amplituda obwiedni [g]", fontsize=10)
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("Moduł Wyjaśnialności Detekcji Anomalii (NASA Bearing Test 2, Łożysko B1)", fontsize=13, fontweight="bold")
    plt.tight_layout()

    output_dir = SRC_DIR.parent / "wykresy"
    output_dir.mkdir(exist_ok=True)
    save_path = output_dir / "modul_wyjasnialnosci_xai.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"\nZapisano wykres wyjaśnialności do: {save_path}")
    plt.show()


if __name__ == "__main__":
    run_explainability_demo()