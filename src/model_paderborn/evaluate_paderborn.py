import torch
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from paderborn_config import PADERBORN_ROOT, DEVICE, SCALER_PATH, MODEL_PATH
from preprocess_paderborn import process_paderborn_mat

def load_evaluation_samples(folder_path, max_files=5):
    """Pomocnicza funkcja do ładowania próbek z wybranego folderu (np. KA01)."""
    files = sorted([f for f in folder_path.glob("**/*.mat") if f.is_file()])
    data = []
    for f in files[:max_files]:
        spectra = process_paderborn_mat(f)
        if spectra is not None:
            data.extend(spectra)
    return np.array(data)

def main():
    print("Ładowanie modelu i skalera Paderborn do ewaluacji...")
    
    # Bezpieczne ładowanie modelu (tak jak w MaFaulDa)
    with MODEL_PATH.open("rb") as model_file:
        model = torch.jit.load(model_file, map_location='cpu')
    model.eval()
    
    scaler = joblib.load(SCALER_PATH)

    # 1. Dane zdrowe (np. z folderu K002 jako klasa 0)
    print("Przetwarzanie testowych danych NORMALNYCH (K002)...")
    healthy_dir = PADERBORN_ROOT / "K002"
    X_normal_raw = load_evaluation_samples(healthy_dir, max_files=5)
    if len(X_normal_raw) == 0:
        print("BŁĄD: Nie znaleziono danych w folderze K002!")
        return
    X_normal_scaled = scaler.transform(X_normal_raw)

    # 2. Dane uszkodzone (np. KA01 - sztuczne uszkodzenie bieżni zewnętrznej jako klasa 1)
    print("Przetwarzanie danych USZKODZONYCH (KA01 - Outer Race Fault)...")
    fault_dir = PADERBORN_ROOT / "KA01"
    if not fault_dir.exists():
        fault_dirs = [d for d in PADERBORN_ROOT.iterdir() if d.is_dir() and d.name.startswith("KA")]
        fault_dir = fault_dirs[0] if fault_dirs else PADERBORN_ROOT
        
    X_fault_raw = load_evaluation_samples(fault_dir, max_files=5)
    if len(X_fault_raw) == 0:
        print("BŁĄD: Nie znaleziono danych w folderze uszkodzeń (KA01)! Sprawdź strukturę folderów.")
        return
    X_fault_scaled = scaler.transform(X_fault_raw)

    # Łączymy dane (0 = Normal, 1 = Awaria)
    X_test = np.vstack([X_normal_scaled, X_fault_scaled])
    y_true = np.array([0] * len(X_normal_scaled) + [1] * len(X_fault_scaled))

    print(f"Zbiór testowy: {len(X_normal_scaled)} próbek normalnych, {len(X_fault_scaled)} próbek z awarią.")

    # Inferencja
    print("Uruchamianie wnioskowania na zbiorze testowym...")
    with torch.no_grad():
        tensor_in = torch.tensor(X_test, dtype=torch.float32)
        outputs = model(tensor_in)
        mse_errors = torch.mean(torch.nn.functional.mse_loss(outputs, tensor_in, reduction='none'), dim=1)
        scores = mse_errors.cpu().numpy()

    # Wyznaczenie progu na podstawie danych normalnych
    normal_scores = scores[:len(X_normal_scaled)]
    threshold = np.mean(normal_scores) + 3 * np.std(normal_scores)

    # Predykcja binarne
    y_pred = np.array([1 if s > threshold else 0 for s in scores])

    # Metryki
    cm = confusion_matrix(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)

    print("\n--- WYNIKI EWALUACJI (Paderborn) ---")
    print(f"Wyznaczony próg (Threshold): {threshold:.6f}")
    print(f"Macierz pomyłek (Confusion Matrix):\n{cm}")
    print(f"Czułość (Recall): {recall:.4f}")
    print(f"Precyzja (Precision): {precision:.4f}")
    print(f"F1-score: {f1:.4f}")

    # Wizualizacja
    plt.figure(figsize=(10, 5))
    plt.plot(scores, label='Anomaly Score (MSE)', color='blue', alpha=0.6)
    plt.axhline(y=threshold, color='r', linestyle='--', label=f'Threshold: {threshold:.5f}')
    plt.axvline(x=len(X_normal_scaled), color='gray', linestyle=':', label='Granica: Normal -> Fault (KA01)')
    plt.title("Ewaluacja detekcji uszkodzeń - Paderborn University Dataset")
    plt.xlabel("Indeks próbki testowej")
    plt.ylabel("Błąd rekonstrukcji (MSE)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    main()