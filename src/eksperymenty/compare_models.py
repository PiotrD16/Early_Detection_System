from pathlib import Path
import sys
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
import torch

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from modele.CNN_1D import CNN_1D
from modele.CNN_2D import CNN_2D
from modele.isolation_forest import isolation_forest
from modele.LSTM_Autoencoder import LSTM_Autoencoder
from modele.mlp_perceptron import MLP_Architecture
from modele.oneclass_svm import oneclass_svm
from przygotowanie_danych.mafaulda_prep import (
    get_mafaulda_representations,
)
from przygotowanie_danych.nasa_bearing_prep import (
    get_nasa_representations,
)
from przygotowanie_danych.paderborn_prep import (
    get_paderborn_representations,
)

# Najlepsze hiperparametry dobrane przez Optunę / GridSearch:
BEST_CONFIGS = {
    "NASA": {
        "iForest": {"contamination": 0.1, "n_estimators": 90},
        "OC-SVM": {"kernel_type": "sigmoid", "nu": 0.05, "gamma": "scale"},
        "MLP": {
            "hidden": 3,
            "latent": 2,
            "lr": 0.0045,
            "batch_size": 12,
            "weight_decay": 5.5e-6,
        },
        "1D-CNN": {
            "hidden": 32,
            "kernel_size": 7,
            "lr": 0.00016,
            "batch_size": 16,
            "weight_decay": 1.5e-4,
        },
        "2D-CNN": {
            "hidden": 32,
            "kernel_size": 7,
            "lr": 0.00016,
            "batch_size": 16,
            "weight_decay": 1.5e-4,
        },
        "LSTM": {
            "hidden_dim": 16,
            "latent_dim": 8,
            "lr": 0.0079,
            "batch_size": 32,
            "weight_decay": 5.3e-3,
        },
    },
    "MAFAULDA": {
        "iForest": {"contamination": 0.1, "n_estimators": 20},
        "OC-SVM": {"kernel_type": "rbf", "nu": 0.005, "gamma": "scale"},
        "MLP": {
            "hidden": 3,
            "latent": 1,
            "lr": 0.0171,
            "batch_size": 16,
            "weight_decay": 5.8e-5,
        },
        "1D-CNN": {
            "hidden": 8,
            "kernel_size": 5,
            "lr": 0.00014,
            "batch_size": 32,
            "weight_decay": 0.043,
        },
        "2D-CNN": {
            "hidden": 32,
            "kernel_size": 5,
            "lr": 0.00041,
            "batch_size": 16,
            "weight_decay": 1.3e-5,
        },
        "LSTM": {
            "hidden_dim": 64,
            "latent_dim": 16,
            "lr": 0.0059,
            "batch_size": 32,
            "weight_decay": 1.2e-5,
        },
    },
    "PADERBORN": {
        "iForest": {"contamination": 0.1, "n_estimators": 100},
        "OC-SVM": {"kernel_type": "rbf", "nu": 0.10, "gamma": "scale"},
        "MLP": {
            "hidden": 18,
            "latent": 3,
            "lr": 0.00031,
            "batch_size": 13,
            "weight_decay": 4.2e-6,
        },
        "1D-CNN": {
            "hidden": 4,
            "kernel_size": 3,
            "lr": 0.00031,
            "batch_size": 64,
            "weight_decay": 1.7e-5,
        },
        "2D-CNN": {
            "hidden": 8,
            "kernel_size": 5,
            "lr": 1.8e-5,
            "batch_size": 64,
            "weight_decay": 0.0055,
        },
        "LSTM": {
            "hidden_dim": 32,
            "latent_dim": 8,
            "lr": 0.0070,
            "batch_size": 16,
            "weight_decay": 4.2e-4,
        },
    },
}
CONFIG_PATH = Path(__file__).with_name("best_model_params.json")


def _load_and_save_configs():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            "Brak przeliczonych parametrów. Uruchom "
            "`python src\\eksperymenty\\run_optuna.py --model ALL` przed ewaluacją."
        )
    with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        tuned_configs = json.load(config_file)
    missing = [
        f"{dataset}/{model_name}"
        for dataset, models in BEST_CONFIGS.items()
        for model_name in models
        if model_name not in tuned_configs.get(dataset, {})
    ]
    if missing:
        raise ValueError(
            "Brakuje przeliczonych parametrów dla "
            + ", ".join(missing)
            + ". Uruchom `python src\\eksperymenty\\run_optuna.py --model ALL`."
        )
    for dataset, models in tuned_configs.items():
        if dataset in BEST_CONFIGS:
            for model_name, params in models.items():
                if model_name in BEST_CONFIGS[dataset]:
                    BEST_CONFIGS[dataset][model_name].update(params)
    with CONFIG_PATH.open("w", encoding="utf-8") as config_file:
        json.dump(BEST_CONFIGS, config_file, indent=2)
    return BEST_CONFIGS


def train_and_eval_pytorch_with_f1(
    model,
    X_train_t,
    X_val_t,
    y_val,
    lr,
    weight_decay,
    batch_size,
    epochs=40,
):
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_train_t),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    loss_fn = torch.nn.MSELoss()

    model.train()
    for _ in range(epochs):
        for (batch_x,) in loader:
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = loss_fn(preds, batch_x)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds_tr = model(X_train_t)
        preds_val = model(X_val_t)

        if X_val_t.ndim == 2:
            err_tr = (
                torch.mean((X_train_t - preds_tr) ** 2, dim=1).cpu().numpy()
            )
            err_val = (
                torch.mean((X_val_t - preds_val) ** 2, dim=1).cpu().numpy()
            )
        elif X_val_t.ndim == 3:
            err_tr = (
                torch.mean((X_train_t - preds_tr) ** 2, dim=(1, 2))
                .cpu()
                .numpy()
            )
            err_val = (
                torch.mean((X_val_t - preds_val) ** 2, dim=(1, 2))
                .cpu()
                .numpy()
            )
        elif X_val_t.ndim == 4:
            err_tr = (
                torch.mean((X_train_t - preds_tr) ** 2, dim=(1, 2, 3))
                .cpu()
                .numpy()
            )
            err_val = (
                torch.mean((X_val_t - preds_val) ** 2, dim=(1, 2, 3))
                .cpu()
                .numpy()
            )

    threshold = np.percentile(err_tr, 97)
    binary_preds = (err_val > threshold).astype(int)

    f1 = f1_score(y_val, binary_preds, pos_label=1, zero_division=0)
    prec = precision_score(y_val, binary_preds, pos_label=1, zero_division=0)
    rec = recall_score(y_val, binary_preds, pos_label=1, zero_division=0)

    fpr, tpr, _ = roc_curve(y_val, err_val)
    roc_auc = auc(fpr, tpr)

    return fpr, tpr, roc_auc, f1, prec, rec


def run_comparison_for_dataset(dataset_name: str):
    print(f"\n{'='*20} BADANIE METRYK DLA: {dataset_name} {'='*20}")
    cfg = _load_and_save_configs()[dataset_name]
    metrics_table = []
    roc_results = {}

    if dataset_name == "NASA":
        representations = get_nasa_representations(no_test=2, bearing="B1")
    elif dataset_name == "MAFAULDA":
        representations = get_mafaulda_representations()
    elif dataset_name == "PADERBORN":
        representations = get_paderborn_representations()

    X_tr_sc, X_v_sc, _, y_v, _ = representations["features"]

    # A. Isolation Forest
    m_if = isolation_forest(
        X_tr_sc,
        contamination=float(cfg["iForest"]["contamination"]),
        n_estimators=int(cfg["iForest"]["n_estimators"]),
    )
    preds_if = np.where(m_if.predict(X_v_sc) == -1, 1, 0)
    scores_if = -m_if.score_samples(X_v_sc)
    fpr, tpr, _ = roc_curve(y_v, scores_if)
    a_if = auc(fpr, tpr)
    roc_results["Isolation Forest"] = (fpr, tpr, a_if)
    metrics_table.append(
        {
            "Model": "Isolation Forest",
            "F1-Score": f1_score(y_v, preds_if, zero_division=0),
            "Precision": precision_score(y_v, preds_if, zero_division=0),
            "Recall": recall_score(y_v, preds_if, zero_division=0),
            "ROC-AUC": a_if,
        }
    )

    # B. One-Class SVM
    m_svm = oneclass_svm(df=X_tr_sc, **cfg["OC-SVM"])
    preds_svm = np.where(m_svm.predict(X_v_sc) == -1, 1, 0)
    scores_svm = -m_svm.decision_function(X_v_sc)
    fpr, tpr, _ = roc_curve(y_v, scores_svm)
    a_svm = auc(fpr, tpr)
    roc_results["One-Class SVM"] = (fpr, tpr, a_svm)
    metrics_table.append(
        {
            "Model": "One-Class SVM",
            "F1-Score": f1_score(y_v, preds_svm, zero_division=0),
            "Precision": precision_score(y_v, preds_svm, zero_division=0),
            "Recall": recall_score(y_v, preds_svm, zero_division=0),
            "ROC-AUC": a_svm,
        }
    )

    # C. MLP Autoencoder
    c_mlp = cfg["MLP"]
    m_mlp = MLP_Architecture(
        n_features_in=X_tr_sc.shape[1],
        hidden=c_mlp["hidden"],
        latent=c_mlp["latent"],
    )
    fpr, tpr, a, f1, p, r = train_and_eval_pytorch_with_f1(
        m_mlp,
        torch.tensor(X_tr_sc, dtype=torch.float32),
        torch.tensor(X_v_sc, dtype=torch.float32),
        y_v,
        lr=c_mlp["lr"],
        weight_decay=c_mlp["weight_decay"],
        batch_size=c_mlp["batch_size"],
    )
    roc_results["MLP Autoencoder"] = (fpr, tpr, a)
    metrics_table.append(
        {
            "Model": "MLP Autoencoder",
            "F1-Score": f1,
            "Precision": p,
            "Recall": r,
            "ROC-AUC": a,
        }
    )

    # 2. Widmo SES (1D-CNN)
    X_tr_fft, X_v_fft, _, _, _ = representations["ses"]

    c_1d = cfg["1D-CNN"]
    X_tr_fft_t = torch.as_tensor(X_tr_fft, dtype=torch.float32)
    X_v_fft_t = torch.as_tensor(X_v_fft, dtype=torch.float32)
    if X_tr_fft_t.ndim == 2:
        X_tr_fft_t = X_tr_fft_t.unsqueeze(1)
        X_v_fft_t = X_v_fft_t.unsqueeze(1)
    m_1d = CNN_1D(
        n_features_in=X_tr_fft_t.shape[1],
        hidden=c_1d["hidden"],
        kernel_size=c_1d["kernel_size"],
    )
    fpr, tpr, a, f1, p, r = train_and_eval_pytorch_with_f1(
        m_1d,
        X_tr_fft_t,
        X_v_fft_t,
        y_v,
        lr=c_1d["lr"],
        weight_decay=c_1d["weight_decay"],
        batch_size=c_1d["batch_size"],
    )
    roc_results["1D-CNN (SES)"] = (fpr, tpr, a)
    metrics_table.append(
        {
            "Model": "1D-CNN (SES)",
            "F1-Score": f1,
            "Precision": p,
            "Recall": r,
            "ROC-AUC": a,
        }
    )

    # 3. STFT obrazy dla 2D-CNN oraz sekwencje ramek STFT dla LSTM
    X_tr_stft, X_v_stft, _, _, _ = representations["stft"]

    # D. 2D-CNN
    c_2d = cfg["2D-CNN"]
    X_tr_stft_t = torch.as_tensor(X_tr_stft, dtype=torch.float32)
    X_v_stft_t = torch.as_tensor(X_v_stft, dtype=torch.float32)
    if X_tr_stft_t.ndim == 3:
        X_tr_stft_t = X_tr_stft_t.unsqueeze(1)
        X_v_stft_t = X_v_stft_t.unsqueeze(1)
    m_2d = CNN_2D(
        in_channels=X_tr_stft_t.shape[1],
        out_channels=c_2d["hidden"],
        kernel_size=c_2d["kernel_size"],
    )
    fpr, tpr, a, f1, p, r = train_and_eval_pytorch_with_f1(
        m_2d,
        X_tr_stft_t,
        X_v_stft_t,
        y_v,
        lr=c_2d["lr"],
        weight_decay=c_2d["weight_decay"],
        batch_size=c_2d["batch_size"],
    )
    roc_results["2D-CNN (STFT)"] = (fpr, tpr, a)
    metrics_table.append(
        {
            "Model": "2D-CNN (STFT)",
            "F1-Score": f1,
            "Precision": p,
            "Recall": r,
            "ROC-AUC": a,
        }
    )

    # E. LSTM Autoencoder
    c_lstm = cfg["LSTM"]
    X_tr_l, X_v_l, _, _, _ = representations["sequence"]
    m_lstm = LSTM_Autoencoder(
        input_dim=X_tr_l.shape[2],
        hidden_dim=c_lstm["hidden_dim"],
        latent_dim=c_lstm["latent_dim"],
    )
    fpr, tpr, a, f1, p, r = train_and_eval_pytorch_with_f1(
        m_lstm,
        torch.tensor(X_tr_l, dtype=torch.float32),
        torch.tensor(X_v_l, dtype=torch.float32),
        y_v,
        lr=c_lstm["lr"],
        weight_decay=c_lstm["weight_decay"],
        batch_size=c_lstm["batch_size"],
    )
    roc_results["LSTM Autoencoder"] = (fpr, tpr, a)
    metrics_table.append(
        {
            "Model": "LSTM Autoencoder",
            "F1-Score": f1,
            "Precision": p,
            "Recall": r,
            "ROC-AUC": a,
        }
    )

    # 4. TABELA WYNIKÓW
    df_metrics = pd.DataFrame(metrics_table)
    print(f"\nTABELA WYNIKÓW DLA {dataset_name}:")
    print(df_metrics.to_string(index=False))

    # 5. WYKRES ROC
    plt.figure(figsize=(9, 7), dpi=120)
    colors = [
        "darkorange",
        "forestgreen",
        "royalblue",
        "red",
        "purple",
        "magenta",
    ]

    for (name, (fpr, tpr, roc_auc)), color in zip(roc_results.items(), colors):
        plt.plot(fpr, tpr, color=color, lw=2.0, label=f"{name} (AUC = {roc_auc:.4f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1.2, label="Losowy (AUC = 0.50)")
    plt.xlim([-0.02, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (Fałszywe Alarmy)", fontsize=11)
    plt.ylabel("True Positive Rate (Czułość)", fontsize=11)
    plt.title(
        f"Porównanie Modeli Detekcji Anomalii — Zbiór {dataset_name}",
        fontsize=13,
        fontweight="bold",
    )
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    for d in ["NASA", "MAFAULDA", "PADERBORN"]:
        run_comparison_for_dataset(d)