import torch
import joblib
import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

src_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(src_dir))

from mafaulda_config import NORMAL_DIR, IMBALANCE_DIR, DEVICE, SCALER_PATH, MODEL_PATH, UNDERHANG_DIR
from preprocess_mafaulda import load_mafaulda_folder

def main():
    print("Ładowanie modelu i skalera do ewaluacji MaFaulDa...")
    with MODEL_PATH.open("rb") as model_file:
        model = torch.jit.load(model_file, map_location="cpu")
    model.eval()
    scaler = joblib.load(SCALER_PATH)

    # 1. Ładujemy dane testowe ze stanu NORMALNEGO (oczekujemy niskiego błędu)
    print("Przetwarzanie testowych danych NORMALNYCH...")
    X_normal_raw = load_mafaulda_folder(NORMAL_DIR, max_files=10)
    X_normal_scaled = scaler.transform(X_normal_raw)
    
    # 2. Ładujemy dane ze stanu USZKODZONEGO (np. IMBALANCE - Niewyważenie)
    print("Przetwarzanie danych USZKODZONYCH (Underhang)...")
    # Szukamy w folderze imbalance
    underhang_ball_fault_dir = UNDERHANG_DIR / "ball_fault"
    if underhang_ball_fault_dir.exists():
        X_fault_raw = load_mafaulda_folder(underhang_ball_fault_dir, max_files=10)
    else:
        # Fallback gdyby struktura folderów była inna
        X_fault_raw = load_mafaulda_folder(IMBALANCE_DIR, max_files=10)
        
    X_fault_scaled = scaler.transform(X_fault_raw)

    # Łączymy dane do wspólnej ewaluacji
    # Najpierw zdrowe (etykieta 0), potem uszkodzone (etykieta 1)
    X_test = np.vstack([X_normal_scaled, X_fault_scaled])
    y_true = np.array([0] * len(X_normal_scaled) + [1] * len(X_fault_scaled))

    print(f"Zbiór testowy: {len(X_normal_scaled)} próbek normalnych, {len(X_fault_scaled)} próbek z awarią.")

    # Inferencja
    scores = []
    print("Uruchamianie wnioskowania na zbiorze testowym...")
    with torch.no_grad():
        tensor_in = torch.tensor(X_test, dtype=torch.float32)
        outputs = model(tensor_in)
        mse_errors = torch.mean(torch.nn.functional.mse_loss(outputs, tensor_in, reduction='none'), dim=1)
        scores = mse_errors.cpu().numpy()

    # Wyznaczenie progu (np. na podstawie średniej i odchylenia z danych normalnych)
    normal_scores = scores[:len(X_normal_scaled)]
    threshold = np.mean(normal_scores) + 3 * np.std(normal_scores)

    # Predykcja binarne (0 lub 1)
    y_pred = np.array([1 if s > threshold else 0 for s in scores])

    # Metryki
    cm = confusion_matrix(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)

    print("\n--- WYNIKI EWALUACJI (MaFaulDa) ---")
    print(f"Wyznaczony próg (Threshold): {threshold:.6f}")
    print(f"Macierz pomyłek (Confusion Matrix):\n{cm}")
    print(f"Czułość (Recall): {recall:.4f}")
    print(f"Precyzja (Precision): {precision:.4f}")
    print(f"F1-score: {f1:.4f}")

    # Sprawdźmy średni błąd dla części normalnej i części z awarią
    print(f"Średni MSE dla Normal: {np.mean(scores[:len(X_normal_scaled)]):.6f}")
    print(f"Średni MSE dla Underhang: {np.mean(scores[len(X_normal_scaled):]):.6f}")

    # Wizualizacja
    plt.figure(figsize=(10, 5))
    plt.plot(scores, label='Anomaly Score (MSE)', color='blue', alpha=0.6)
    plt.axhline(y=threshold, color='r', linestyle='--', label=f'Threshold: {threshold:.5f}')
    plt.axvline(x=len(X_normal_scaled), color='gray', linestyle=':', label='Granica: Normal -> Imbalance')
    plt.title("Ewaluacja detekcji niewyważenia (MaFaulDa Dataset)")
    plt.xlabel("Indeks próbki testowej")
    plt.ylabel("Błąd rekonstrukcji (MSE)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    main()