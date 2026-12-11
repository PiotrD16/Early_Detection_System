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
from przygotowanie_danych.nasa_bearing_prep import get_nasa_data

nasa_params = {
    "hidden": 3,
    "latent": 2,
    "lr": 0.00447,
    "batch_size": 12,
    "weight_decay": 5.5e-6,
    "epochs": 60,
}


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    print("1. Pobieranie danych NASA Bearing (Test 2, Łożysko B1)...")
    X_train, X_val, X_test, y_val, y_test = get_nasa_data(
        no_test=2, bearing="B1", use_fft=False
    )
    input_dim = X_train.shape[1]  # 4 cechy: RMS, Kurtosis, Skewness, Centroid
    print(f" -> Liczba cech wejściowych: {input_dim}")

    print("2. Trening modelu referencyjnego...")
    model = MLP_Architecture(
        input_dim,
        latent=int(nasa_params["latent"]),
        hidden=int(nasa_params["hidden"]),
    )
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=nasa_params["lr"],
        weight_decay=nasa_params["weight_decay"],
    )

    dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32))
    data_loader = DataLoader(
        dataset,
        batch_size=int(nasa_params["batch_size"]),
        shuffle=True,
        drop_last=True,
    )

    model.train()
    for epoch in range(int(nasa_params["epochs"])):
        for (batch,) in data_loader:
            optimizer.zero_grad()
            prediction = model(batch)
            loss = criterion(prediction, batch)
            loss.backward()
            optimizer.step()

    print("3. Automatyczny dobór optymalnego progu (Wskaźnik Youdena)...")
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

    print("\n--- WERYFIKACJA W PYTHONIE PRZED EKSPORTEM ---")
    print(
        classification_report(
            y_val,
            (val_errors > best_threshold).astype(int),
            target_names=["Zdrowe (0)", "Anomalia (1)"],
        )
    )

    print("4. Eksport modelu TorchScript (.pt)...")
    dummy_input = torch.randn(1, input_dim, dtype=torch.float32)
    traced_model = torch.jit.trace(model, dummy_input)

    output_dir = SRC_DIR.parent / "exported_model"
    output_dir.mkdir(exist_ok=True)

    model_path = output_dir / "mlp_autoencoder_nasa.pt"
    traced_model.save(str(model_path))
    print(f" -> Zapisano model: {model_path}")

    config_data = {
        "dataset": "NASA",
        "input_dim": input_dim,
        "optimal_threshold": best_threshold,
    }

    config_path = output_dir / "model_config_nasa.json"
    with open(config_path, "w") as f:
        json.dump(config_data, f, indent=4)
    print(f" -> Zapisano konfigurację do: {config_path}")

    print("5. Zapis zbalansowanych próbek testowych (CSV) dla C++...")
    idx_healthy = np.where(y_val == 0)[0][:30]
    idx_damaged = np.where(y_test == 1)[0][:30]

    X_h = X_val[idx_healthy]
    y_h = np.zeros((len(idx_healthy), 1))

    X_d = X_test[idx_damaged]
    y_d = np.ones((len(idx_damaged), 1))

    column_names = ["RMS", "Kurtosis", "Skewness", "Freq_Centroid", "Is_Anomaly"]
    df_samples = pd.DataFrame(
        np.hstack([np.vstack([X_h, X_d]), np.vstack([y_h, y_d])]),
        columns=column_names,
    )

    csv_path = output_dir / "test_samples_nasa.csv"
    df_samples.to_csv(csv_path, index=False)
    print(f" -> Zapisano 60 zbalansowanych próbek (30 zdrowych + 30 awarii) do: {csv_path}")


if __name__ == "__main__":
    main()