from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from modele.mlp_perceptron import MLP_Architecture
from preprocessing import pipeline
from przygotowanie_danych.mafaulda_prep import get_mafaulda_data
from przygotowanie_danych.nasa_bearing_prep import get_nasa_data
from przygotowanie_danych.paderborn_prep import get_paderborn_data

MLP_CONFIGS = {
    "NASA": {
        "hidden": 3,
        "latent": 2,
        "lr": 0.0045,
        "batch_size": 12,
        "weight_decay": 5.5e-6,
        "epochs": 40,
    },
    "MAFAULDA": {
        "hidden": 3,
        "latent": 1,
        "lr": 0.0171,
        "batch_size": 16,
        "weight_decay": 5.8e-5,
        "epochs": 40,
    },
    "PADERBORN": {
        "hidden": 18,
        "latent": 3,
        "lr": 0.00031,
        "batch_size": 13,
        "weight_decay": 4.2e-6,
        "epochs": 50,
    },
}


def train_mlp(model, X_train, cfg):
    """Trenuje model MLP Autoencoder wyłącznie na stanie zdrowym (X_train)."""
    dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32))
    loader = DataLoader(
        dataset, batch_size=cfg["batch_size"], shuffle=True, drop_last=True
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(cfg["epochs"]):
        for (batch_x,) in loader:
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = loss_fn(preds, batch_x)
            loss.backward()
            optimizer.step()

    return model


def evaluate_mlp_pr(dataset_name: str):
    print(
        f"\n{'='*25} EWALUACJA PRECYZJI I CZUŁOŚCI: {dataset_name} {'='*25}"
    )
    cfg = MLP_CONFIGS[dataset_name]

    if dataset_name == "NASA":
        X_train, X_val, X_test, y_val, y_test = get_nasa_data(
            no_test=2, bearing="B1"
        )
    elif dataset_name == "MAFAULDA":
        X_train, X_val, X_test, y_val, y_test = get_mafaulda_data(
            column_name="Underhang_Axial"
        )
    elif dataset_name == "PADERBORN":
        X_train, X_val, X_test, y_val, y_test = get_paderborn_data()

    # 2. Skalowanie cech
    pipe = pipeline.get_pipeline()
    X_train_sc = pipe.fit_transform(X_train)
    X_val_sc = pipe.transform(X_val)
    X_test_sc = pipe.transform(X_test)

    input_dim = X_train_sc.shape[1]
    model = MLP_Architecture(n_features_in=input_dim, hidden=cfg["hidden"], latent=cfg["latent"])
    model = train_mlp(model, X_train_sc, cfg)


    model.eval()
    with torch.no_grad():
        X_v_t = torch.tensor(X_val_sc, dtype=torch.float32)
        err_val = (torch.mean((X_v_t - model(X_v_t)) ** 2, dim=1).cpu().numpy())

        X_te_t = torch.tensor(X_test_sc, dtype=torch.float32)
        anomaly_scores = (torch.mean((X_te_t - model(X_te_t)) ** 2, dim=1).cpu().numpy())

    precisions, recalls, thresholds = precision_recall_curve(y_val, err_val)
    f1_scores = (2 * (precisions * recalls) / (precisions + recalls + 1e-8))

    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[min(best_idx, len(thresholds) - 1)]

    binary_preds = (anomaly_scores > best_threshold).astype(int)

    precision = precision_score(y_test, binary_preds, zero_division=0)
    recall = recall_score(y_test, binary_preds, zero_division=0)
    f1 = f1_score(y_test, binary_preds, zero_division=0)

    prec_curve, rec_curve, _ = precision_recall_curve(y_test, anomaly_scores)
    pr_auc = auc(rec_curve, prec_curve)

    print(f"Optymalny próg detekcji (z walidacji): {best_threshold:.6f}")
    print(f"Precision (Precyzja):  {precision:.4f}")
    print(f"Recall (Czułość):     {recall:.4f}")
    print(f"F1-Score:             {f1:.4f}")
    print(f"PR-AUC:               {pr_auc:.4f}\n")

    print("Szczegółowy Raport Klasyfikacji na zbiorze TESTOWYM:")
    print(
        classification_report(
            y_test,
            binary_preds,
            labels=[0, 1],
            target_names=["Zdrowe (0)", "Anomalia (1)"],
            zero_division=0,
        )
    )

    # 7. Rysowanie wykresu Precision-Recall
    plt.figure(figsize=(7, 5), dpi=110)
    plt.plot(
        rec_curve,
        prec_curve,
        color="royalblue",
        lw=2.5,
        label=f"MLP Autoencoder (PR-AUC = {pr_auc:.4f})",
    )
    plt.axhline(
        y=precision,
        color="crimson",
        linestyle="--",
        alpha=0.6,
        label=f"Punkt roboczy: Prec={precision:.2f}, Rec={recall:.2f}",
    )
    plt.xlim([0.0, 1.05])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall (Czułość / Wykrywalność awarii)", fontsize=11)
    plt.ylabel("Precision (Precyzja / Wiarygodność alarmu)", fontsize=11)
    plt.title(
        f"Krzywa Precision-Recall — MLP Autoencoder ({dataset_name})",
        fontsize=12,
        fontweight="bold",
    )
    plt.legend(loc="lower left", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

    return {
        "Dataset": dataset_name,
        "Optimal_Threshold": best_threshold,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "PR-AUC": pr_auc,
    }


if __name__ == "__main__":
    results = []
    for ds in ["NASA", "MAFAULDA", "PADERBORN"]:
        res = evaluate_mlp_pr(ds)
        results.append(res)

    print("\n" + "=" * 65)
    print("   PODSUMOWANIE METRYK PRECYZJI I CZUŁOŚCI (OPTYMALNY PRÓG)")
    print("=" * 65)
    print(pd.DataFrame(results).to_string(index=False))