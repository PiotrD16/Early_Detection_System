import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, roc_curve
import torch
from torch.utils.data import DataLoader, TensorDataset

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from modele.mlp_perceptron import MLP_Architecture
from przygotowanie_danych.mafaulda_prep import get_mafaulda_data

# Zwycięskie hiperparametry MLP wyznaczone przez Optunę dla MAFAULDA:
mafaulda_params = {
    "hidden": 3,
    "latent": 1,
    "lr": 0.0171,
    "batch_size": 16,
    "weight_decay": 5.8e-5,
    "epochs": 80,
}


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    print("1. Pobieranie danych MAFAULDA (zmienne obroty 12-60 Hz)...")
    X_train, X_val, X_test, y_val, y_test = get_mafaulda_data()
    input_dim = X_train.shape[1]
    print(f" -> Liczba cech wejściowych: {input_dim}")

    print("2. Trening modelu referencyjnego...")
    model = MLP_Architecture(
        input_dim,
        latent=int(mafaulda_params["latent"]),
        hidden=int(mafaulda_params["hidden"]),
    )
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=mafaulda_params["lr"],
        weight_decay=mafaulda_params["weight_decay"],
    )

    dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32))
    data_loader = DataLoader(
        dataset,
        batch_size=int(mafaulda_params["batch_size"]),
        shuffle=True,
        drop_last=True,
    )

    model.train()
    for epoch in range(int(mafaulda_params["epochs"])):
        for (batch,) in data_loader:
            optimizer.zero_grad()
            prediction = model(batch)
            loss = criterion(prediction, batch)
            loss.backward()
            optimizer.step()

    print("3. Automatyczny dobór optymalnego progu (Wskaźnik Youdena J = TPR - FPR)...")
    model.eval()
    with torch.no_grad():
        X_val_t = torch.tensor(X_val, dtype=torch.float32)
        val_errors = (
            torch.mean((X_val_t - model(X_val_t)) ** 2, dim=1).cpu().numpy()
        )

    fpr, tpr, threshs = roc_curve(y_val, val_errors)
    youden_j = tpr - fpr
    best_threshold = float(threshs[np.argmax(youden_j)])
    print(f" -> Wyznaczony optymalny próg detekcji: {best_threshold:.6f}")

    # Weryfikacja na całym zbiorze testowym w Pythonie:
    with torch.no_grad():
        X_te_t = torch.tensor(X_test, dtype=torch.float32)
        test_err = (
            torch.mean((X_te_t - model(X_te_t)) ** 2, dim=1).cpu().numpy()
        )

    print("\n--- WERYFIKACJA W PYTHONIE PRZED EKSPORTEM DO C++ ---")
    print(
        classification_report(
            y_test,
            (test_err > best_threshold).astype(int),
            target_names=["Zdrowe Normal (0)", "Anomalia (1)"],
        )
    )

    print("4. Eksport modelu TorchScript (.pt)...")
    dummy_input = torch.randn(1, input_dim, dtype=torch.float32)
    traced_model = torch.jit.trace(model, dummy_input)

    output_dir = SRC_DIR.parent / "exported_model"
    output_dir.mkdir(exist_ok=True)

    # Zapisujemy pod dokładnie taką samą nazwą (lub nową, pamiętaj w C++)
    model_path = output_dir / "mlp_autoencoder_mafaulda.pt"
    traced_model.save(str(model_path))
    print(f" -> Zapisano model: {model_path}")

    config_data = {
        "dataset": "MAFAULDA",
        "input_dim": input_dim,
        "optimal_threshold": best_threshold,
    }

    config_path = output_dir / "model_config_mafaulda.json"
    with open(config_path, "w") as f:
        json.dump(config_data, f, indent=4)
    print(f" -> Zapisano konfigurację do: {config_path}")

    print("5. Zapis próbek testowych (CSV) dla C++...")
    y_test_np = (
        y_test.to_numpy() if hasattr(y_test, "to_numpy") else np.array(y_test)
    )

    # Bierzemy WSZYSTKIE zdrowe próbki testowe (~8 szt.) i 20 losowych awarii:
    idx_healthy = np.where(y_test_np == 0)[0]
    idx_damaged = np.where(y_test_np == 1)[0][:20]
    selected_indices = np.concatenate([idx_healthy, idx_damaged])

    X_selected = X_test[selected_indices]
    y_selected = y_test_np[selected_indices].reshape(-1, 1)

    column_names = [
        "Rotation_Frequency",
        *[
            f"{axis}_{feature}"
            for axis in (
                "Underhang_Axial",
                "Underhang_Radial",
                "Underhang_Tangential",
            )
            for feature in ("RMS", "Kurtosis", "Skewness", "Freq_Centroid")
        ],
        "Is_Anomaly",
    ]
    df_samples = pd.DataFrame(
        np.hstack([X_selected, y_selected]), columns=column_names
    )
    csv_path = output_dir / "test_samples_mafaulda.csv"
    df_samples.to_csv(csv_path, index=False)
    print(
        f" -> Zapisano {len(selected_indices)} próbek ({len(idx_healthy)} zdrowych + {len(idx_damaged)} awarii) do: {csv_path}"
    )


if __name__ == "__main__":
    main()