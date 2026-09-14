import torch
import joblib
import numpy as np
import matplotlib.pyplot as plt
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

    # Ground truth (dla Set 1, Bearing 3 awaria zaczyna się pod koniec, np. ostatnie 100 plików)
    anomaly_start_index = len(all_files) - 100
    y_true = np.zeros(len(all_files))
    y_true[anomaly_start_index:] = 1

    # Próg na podstawie zbioru walidacyjnego (pliki 100-150)
    val_scores = test_scores[100:150]
    threshold = np.mean(val_scores) + 4 * np.std(val_scores)

    y_pred = np.array([1 if score > threshold else 0 for score in test_scores])

    cm = confusion_matrix(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)

    failure_zone_preds = y_pred[anomaly_start_index:]
    first_detection_idx = np.where(failure_zone_preds == 1)[0]
    if len(first_detection_idx) > 0:
        files_before_official = anomaly_start_index + first_detection_idx[0]
        edr = len(all_files) - files_before_official
    else:
        edr = 0

    print("\n--- WYNIKI EWALUACJI (1D CNN) ---")
    print(f"Wyznaczony próg (Threshold): {threshold:.6f}")
    print(f"Macierz pomyłek (Confusion Matrix):\n{cm}")
    print(f"Czułość (Recall): {recall:.4f}")
    print(f"Precyzja (Precision): {precision:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"Earliest Detection Rate (EDR): Wykryto awarię o {edr} plików wcześniej.")

    plt.figure(figsize=(12, 6))
    plt.plot(test_scores, label='Anomaly Score (1D CNN MSE)', color='blue')
    plt.axhline(y=threshold, color='r', linestyle='--', label=f'Threshold: {threshold:.5f}')
    plt.axvline(x=anomaly_start_index, color='gray', linestyle=':', label='Początek oficjalnej awarii')
    plt.title("Ewaluacja modelu 1D CNN na zbiorze testowym (NASA IMS)")
    plt.xlabel("Indeks pliku (Czas)")
    plt.ylabel("Błąd rekonstrukcji (MSE)")
    plt.yscale('log')
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.show()

if __name__ == "__main__":
    main()