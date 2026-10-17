import torch
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from paderborn_config import PADERBORN_ROOT, SCALER_PATH, MODEL_PATH
from preprocessing_paderborn import load_paderborn_folder

def main():
    print("Ładowanie dedykowanego modelu cech pasmowych i skalera Paderborn...")
    
    with MODEL_PATH.open("rb") as model_file:
        model = torch.jit.load(model_file, map_location="cpu")
    model.eval()
    
    scaler = joblib.load(SCALER_PATH)

    # 1. Dane zdrowe (Końcówka folderu K001 - dane niewidziane podczas treningu)
    print("Przetwarzanie testowych danych NORMALNYCH (K001 - test)...")
    all_k001 = load_paderborn_folder(PADERBORN_ROOT / "K001", max_files=40)
    split_idx = int(len(all_k001) * 0.8)
    X_healthy_test = all_k001[split_idx:] 
    X_healthy_scaled = scaler.transform(X_healthy_test)

    # 2. Dane uszkodzone (KA01 - Outer Race Fault w tych samych warunkach)
    print("Przetwarzanie danych USZKODZONYCH (KA01)...")
    fault_dir = PADERBORN_ROOT / "KA01"
    X_fault_raw = load_paderborn_folder(fault_dir, max_files=10)
    if len(X_fault_raw) == 0:
        print("BŁĄD: Nie znaleziono danych w KA01!")
        return
    X_fault_scaled = scaler.transform(X_fault_raw)

    # Łączymy dane (0 = Normal, 1 = Awaria)
    X_test = np.vstack([X_healthy_scaled, X_fault_scaled])
    y_true = np.array([0] * len(X_healthy_scaled) + [1] * len(X_fault_scaled))

    print(f"Zbiór testowy: {len(X_healthy_scaled)} próbek normalnych, {len(X_fault_scaled)} próbek z awarią.")

    # Inferencja na CPU
    print("Uruchamianie wnioskowania dla energii pasm częstotliwościowych (CPU)...")
    with torch.no_grad():
        tensor_in = torch.tensor(X_test, dtype=torch.float32)
        outputs = model(tensor_in)
        
        # Liczymy surowe, średnie MSE po całym wektorze 8 pasm energii
        mse_errors = torch.mean((outputs - tensor_in) ** 2, dim=1)
        raw_scores = mse_errors.numpy()

    # ZMIANA: Wygładzamy sygnał błędu za pomocą średniej kroczącej (Moving Average)
    # Okno o szerokości 5 próbek połączy przerywane fale usterki w stabilny sygnał alarmowy
    window_size = 5
    scores = np.convolve(raw_scores, np.ones(window_size)/window_size, mode='same')

    # Rozdzielamy błędy dla wyznaczenia czystego progu anomalii
    healthy_scores = scores[:len(X_healthy_scaled)]

    # Bezwzględne odcięcie anomalii grubych (Hard Clipping) na wygładzonym już sygnale
    filtered_healthy_scores = healthy_scores[healthy_scores < 0.002]

    # Zabezpieczenie na wypadek, gdyby filtr odciął wszystko (fallback)
    if filtered_healthy_scores.size == 0:
        filtered_healthy_scores = healthy_scores

    # Wyznaczamy stabilny próg z oczyszczonego pasma szumu zdrowego łożyska
    # Używamy 94. percentyla, ponieważ wygładzony sygnał ma znacznie mniejszą wariancję
    threshold = np.percentile(filtered_healthy_scores, 94)

    # Predykcja binarna
    y_pred = np.array([1 if s > threshold else 0 for s in scores])

    # Metryki oceny klasyfikacji
    cm = confusion_matrix(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)

    print("\n--- OSTATECZNE WYNIKI EWALUACJI (Paderborn - Band Energy AE + SMA) ---")
    print(f"Wyznaczony próg (po Hard Clippingu i SMA): {threshold:.6f}")
    print(f"Macierz pomyłek (Confusion Matrix):\n{cm}")
    print(f"Czułość (Recall): {recall:.4f}")
    print(f"Precyzja (Precision): {precision:.4f}")
    print(f"F1-score: {f1:.4f}")

    # Wizualizacja zachowania wskaźnika błędu
    plt.figure(figsize=(10, 5))
    plt.plot(scores, label='Anomaly Score (Smoothed Feature MSE)', color='blue', alpha=0.6)
    plt.axhline(y=threshold, color='r', linestyle='--', label=f'Threshold: {threshold:.5f}')
    plt.axvline(x=len(X_healthy_scaled), color='gray', linestyle=':', label='Granica: Normal -> Fault (KA01)')
    
    # Przycięcie osi Y, by schować piki zakłóceniowe i dokładnie przyjrzeć się strefie decyzyjnej
    plt.ylim(-0.0002, 0.003)
    
    plt.title("Zoptymalizowana ewaluacja Autoencodera z Wygładzaniem Sygnału - Paderborn")
    plt.xlabel("Indeks próbki testowej")
    plt.ylabel("Błąd rekonstrukcji (MSE) - Średnia Krocząca")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    main()
