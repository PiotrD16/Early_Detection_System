import torch
import joblib
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from config import PATHDIR, DEVICE, SCALER_PATH, MODEL_PATH
from preprocessing import process_single_file

def main():
    all_files = sorted([f for f in PATHDIR.iterdir() if f.is_file()])
    
    print("\nŁadowanie modelu i skalera do ewaluacji...")
    with MODEL_PATH.open("rb") as model_file:
        model = torch.jit.load(model_file, map_location="cpu")
    model.eval()
    scaler = joblib.load(SCALER_PATH)

    test_scores = []
    print("Przetwarzanie zbioru testowego...")
    with torch.no_grad():
        for i, f in enumerate(all_files):
            windows = process_single_file(f)
            if windows is not None:
                scaled = scaler.transform(windows)
                tensor_in = torch.tensor(scaled, dtype=torch.float32)
                outputs = model(tensor_in)
                file_loss = torch.mean(torch.nn.functional.mse_loss(outputs, tensor_in, reduction='none')).item()
                test_scores.append(file_loss)
            else:
                test_scores.append(0.0)
            
            if i % 200 == 0:
                print(f"Przetworzono plik {i}/{len(all_files)}")

    # 1. Wygładzanie sygnału (Średnia krocząca - usuwa pojedyncze szumy)
    score_series = pd.Series(test_scores)
    test_scores_smooth = score_series.rolling(window=5, min_periods=1).mean().values

    # 2. Ground truth (Zgodnie z dokumentacją, awaria następuje pod koniec)
    anomaly_start_index = len(all_files) - 100
    y_true = np.zeros(len(all_files))
    y_true[anomaly_start_index:] = 1

    # 3. Wyznaczenie progu na podstawie bezpiecznej strefy (zapas 20% ponad max ze zdrowej części)
    threshold = np.max(test_scores[:1500]) * 1.3

    # 4. Sprawdzenie przekroczenia progu na wygładzonym sygnale
    raw_preds = [1 if score > threshold else 0 for score in test_scores_smooth]

    # 5. Histereza - filtracja czasowa (alarm dopiero po 3 plikach z rzędu powyżej progu)
    y_pred = np.zeros_like(raw_preds)
    consecutive_required = 7
    for i in range(consecutive_required, len(raw_preds)):
        if sum(raw_preds[i - consecutive_required + 1 : i + 1]) == consecutive_required:
            y_pred[i] = 1

    # Obliczanie metryk
    cm = confusion_matrix(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)

    # Earliest Detection Rate (EDR)
    failure_zone_preds = y_pred[anomaly_start_index:]
    first_detection_idx = np.where(failure_zone_preds == 1)[0]
    if len(first_detection_idx) > 0:
        files_before_official = anomaly_start_index + first_detection_idx[0]
        edr = len(all_files) - files_before_official
    else:
        edr = 0

    print("\n--- WYNIKI EWALUACJI (1D CNN - ZOPTYMALIZOWANE) ---")
    print(f"Wyznaczony próg (Threshold): {threshold:.6f}")
    print(f"Macierz pomyłek (Confusion Matrix):\n{cm}")
    print(f"Czułość (Recall): {recall:.4f}")
    print(f"Precyzja (Precision): {precision:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"Earliest Detection Rate (EDR): Wykryto awarię o {edr} plików wcześniej.")

    # Wykres z wygładzoną linią
    plt.figure(figsize=(12, 6))
    plt.plot(test_scores_smooth, label='Wygładzony Anomaly Score (SMA)', color='blue')
    plt.axhline(y=threshold, color='r', linestyle='--', label=f'Threshold: {threshold:.5f}')
    plt.axvline(x=anomaly_start_index, color='gray', linestyle=':', label='Początek oficjalnej awarii')
    plt.title("Ewaluacja zoptymalizowanego modelu 1D CNN na zbiorze testowym (NASA IMS)")
    plt.xlabel("Indeks pliku (Czas)")
    plt.ylabel("Wygładzony Błąd rekonstrukcji (MSE)")
    plt.yscale('log')
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.show()

if __name__ == "__main__":
    main()