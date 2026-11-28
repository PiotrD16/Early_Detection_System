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
from przygotowanie_danych.paderborn_prep import get_paderborn_data

paderborn_params = {
    "hidden": 18,
    "latent": 3,
    "lr": 0.00031,
    "batch_size": 13,
    "weight_decay": 4.2e-6,
    "epochs": 150,
}


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    print("1. Pobieranie danych Paderborn (z warunkami pracy: RPM, Torque, Force)...")
    # Włączamy parametry operacyjne!
    X_train, X_val, X_test, y_val, y_test = get_paderborn_data(
        include_operating_conditions=True
    )
    input_dim = X_train.shape[1]  # Teraz wynosi 9 (3 parametry pracy + 6 drgań)
    print(f" -> Liczba cech wejściowych: {input_dim}")

    print("2. Trening modelu referencyjnego...")
    model = MLP_Architecture(
        input_dim,
        latent=int(paderborn_params["latent"]),
        hidden=int(paderborn_params["hidden"]),
    )
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=paderborn_params["lr"],
        weight_decay=paderborn_params["weight_decay"],
    )

    dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32))
    data_loader = DataLoader(
        dataset,
        batch_size=int(paderborn_params["batch_size"]),
        shuffle=True,
        drop_last=True,
    )

    model.train()
    for epoch in range(int(paderborn_params["epochs"])):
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

    # Weryfikacja w Pythonie przed eksportem na zbiorze testowym:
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
            target_names=["Zdrowe K006 (0)", "Anomalia (1)"],
        )
    )

    print("4. Eksport modelu TorchScript (.pt)...")
    dummy_input = torch.randn(1, input_dim, dtype=torch.float32)
    traced_model = torch.jit.trace(model, dummy_input)

    output_dir = SRC_DIR.parent / "exported_model"
    output_dir.mkdir(exist_ok=True)

    model_path = output_dir / "mlp_autoencoder_paderborn.pt"
    traced_model.save(str(model_path))
    print(f" -> Zapisano model: {model_path}")

    config_data = {
        "dataset": "PADERBORN",
        "input_dim": input_dim,
        "optimal_threshold": best_threshold,
    }

    config_path = output_dir / "model_config.json"
    with open(config_path, "w") as f:
        json.dump(config_data, f, indent=4)
    print(f" -> Zapisano konfigurację do: {config_path}")

    print("5. Zapis zbalansowanych próbek testowych (CSV) dla C++...")
    y_test_np = (
        y_test.to_numpy() if hasattr(y_test, "to_numpy") else np.array(y_test)
    )

    idx_healthy = np.where(y_test_np == 0)[0][:30]
    idx_damaged = np.where(y_test_np == 1)[0][:30]  # W pełni zbalansowane 30 vs 30!
    selected_indices = np.concatenate([idx_healthy, idx_damaged])

    X_selected = X_test[selected_indices]
    y_selected = y_test_np[selected_indices].reshape(-1, 1)

    column_names = [
        "RPM",
        "Torque_Nm",
        "Force_N",
        "RMS",
        "Kurtosis",
        "Skewness",
        "Centroid",
        "HF_Energy",
        "Hilbert_Kurt",
        "Is_Anomaly",
    ]
    df_samples = pd.DataFrame(
        np.hstack([X_selected, y_selected]), columns=column_names
    )
    csv_path = output_dir / "test_samples.csv"
    df_samples.to_csv(csv_path, index=False)
    print(f" -> Zapisano 60 zbalansowanych próbek (30 zdrowych + 30 awarii) do: {csv_path}")


if __name__ == "__main__":
    main()