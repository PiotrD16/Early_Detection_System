from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from sklearn.svm import OneClassSVM
import torch
from torch.utils.data import DataLoader, TensorDataset

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from modele.mlp_perceptron import MLP_Architecture
from przygotowanie_danych.mafaulda_prep import get_mafaulda_data

AXES_COLS = ["Underhang_Axial", "Underhang_Radial", "Underhang_Tangential"]


def load_all_mafaulda_3axes() -> dict:
    """Return all MAFAULDA splits using the shared Randall–Antoni features."""
    X_train, X_val, X_test, y_val, y_test = get_mafaulda_data()
    feature_names = ["Rotation_Frequency"] + [
        f"{axis}_{feature}"
        for axis in AXES_COLS
        for feature in (
            "RMS",
            "Kurtosis",
            "Skewness",
            "Crest_Factor",
            "Margin_Factor",
            "Shape_Factor",
            "Freq_Centroid",
            "Freq_RMS",
        )
    ]
    return {
        "train": X_train,
        "val": X_val,
        "test": X_test,
        "y_val": y_val,
        "y_test": y_test,
        "feature_names": feature_names,
    }


def evaluate_axis_config(data: dict, config_name: str, feature_cols: list[str]):
    """Evaluate axis feature subsets without changing the shared data split."""
    feature_indices = [
        data["feature_names"].index(name) for name in feature_cols
    ]
    X_train = data["train"][:, feature_indices]
    X_val = data["val"][:, feature_indices]
    X_test = data["test"][:, feature_indices]
    y_val = data["y_val"]
    y_test = data["y_test"]

    results = []

    # 1. Isolation Forest (szybki dobór na Val)
    best_if, best_if_f1 = None, -1
    for n_est in [50, 100]:
        for cont in [0.01, 0.05, 0.1]:
            m = IsolationForest(n_estimators=n_est, contamination=cont, random_state=42, n_jobs=-1)
            m.fit(X_train)
            preds_v = np.where(m.predict(X_val) == -1, 1, 0)
            f1_v = f1_score(y_val, preds_v, zero_division=0)
            if f1_v > best_if_f1:
                best_if_f1, best_if = f1_v, m

    preds_if = np.where(best_if.predict(X_test) == -1, 1, 0)
    scores_if = -best_if.score_samples(X_test)
    results.append({
        "Konfiguracja": config_name,
        "Model": "Isolation Forest",
        "F1-Score": f1_score(y_test, preds_if, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, scores_if),
    })

    # 2. One-Class SVM (dobór nu na Val)
    best_svm, best_svm_f1 = None, -1
    for nu in [0.005, 0.01, 0.05, 0.1]:
        m = OneClassSVM(kernel="rbf", gamma="scale", nu=nu)
        m.fit(X_train)
        preds_v = np.where(m.predict(X_val) == -1, 1, 0)
        f1_v = f1_score(y_val, preds_v, zero_division=0)
        if f1_v > best_svm_f1:
            best_svm_f1, best_svm = f1_v, m

    preds_svm = np.where(best_svm.predict(X_test) == -1, 1, 0)
    scores_svm = -best_svm.decision_function(X_test)
    results.append({
        "Konfiguracja": config_name,
        "Model": "One-Class SVM",
        "F1-Score": f1_score(y_test, preds_svm, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, scores_svm),
    })

    # 3. MLP Autoencoder (dobór progu Youdenem na Val)
    torch.manual_seed(42)
    in_dim = X_train.shape[1]
    hidden_dim = 16 if in_dim > 6 else 6
    latent_dim = 4 if in_dim > 6 else 2

    mlp = MLP_Architecture(n_features_in=in_dim, hidden=hidden_dim, latent=latent_dim)
    opt = torch.optim.AdamW(mlp.parameters(), lr=0.01, weight_decay=1e-4)
    loss_fn = torch.nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32)), batch_size=16, shuffle=True, drop_last=True)

    mlp.train()
    for _ in range(60):
        for (bx,) in loader:
            opt.zero_grad()
            loss = loss_fn(mlp(bx), bx)
            loss.backward()
            opt.step()

    mlp.eval()
    with torch.no_grad():
        Xv_t = torch.tensor(X_val, dtype=torch.float32)
        Xt_t = torch.tensor(X_test, dtype=torch.float32)
        err_val = torch.mean((Xv_t - mlp(Xv_t)) ** 2, dim=1).numpy()
        err_test = torch.mean((Xt_t - mlp(Xt_t)) ** 2, dim=1).numpy()

    fpr, tpr, threshs = roc_curve(y_val, err_val)
    best_thresh = threshs[np.argmax(tpr - fpr)]
    preds_mlp = (err_test > best_thresh).astype(int)

    results.append({
        "Konfiguracja": config_name,
        "Model": "MLP Autoencoder",
        "F1-Score": f1_score(y_test, preds_mlp, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, err_test),
    })

    return results


def main():
    data = load_all_mafaulda_3axes()
    print(
        f"Załadowano podziały MAFAULDA: Train={len(data['train'])}, "
        f"Val={len(data['val'])} (usterki={sum(data['y_val'])}), "
        f"Test={len(data['test'])} (usterki={sum(data['y_test'])})\n"
    )

    configs = {
        "Tylko Axial": ["Rotation_Frequency", "Underhang_Axial_RMS", "Underhang_Axial_Kurtosis", "Underhang_Axial_Skewness", "Underhang_Axial_Freq_Centroid"],
        "Tylko Radial": ["Rotation_Frequency", "Underhang_Radial_RMS", "Underhang_Radial_Kurtosis", "Underhang_Radial_Skewness", "Underhang_Radial_Freq_Centroid"],
        "Tylko Tangential": ["Rotation_Frequency", "Underhang_Tangential_RMS", "Underhang_Tangential_Kurtosis", "Underhang_Tangential_Skewness", "Underhang_Tangential_Freq_Centroid"],
        "Fuzja 3 osi": ["Rotation_Frequency"] + [f"{ax}_{m}" for ax in AXES_COLS for m in ["RMS", "Kurtosis", "Skewness", "Freq_Centroid"]],
    }

    all_results = []
    for name, cols in configs.items():
        print(f"Testowanie wariantu: {name} ({len(cols)} cech)...")
        all_results.extend(evaluate_axis_config(data, name, cols))

    df_res = pd.DataFrame(all_results)
    print("\nWyniki porównania dla zbioru MaFaulDa:\n")
    print(df_res.to_string(index=False))

    # Wykres słupkowy porównujący ROC-AUC
    pivot_auc = df_res.pivot(index="Konfiguracja", columns="Model", values="ROC-AUC").reindex(configs.keys())
    ax = pivot_auc.plot(kind="bar", figsize=(10, 6), rot=0, width=0.75)
    ax.set_title("Porównanie skuteczności (ROC-AUC) dla poszczególnych osi pomiarowych — MAFAULDA (wszystkie usterki)", fontsize=12, fontweight="bold")
    ax.set_ylabel("ROC-AUC")
    ax.set_xlabel("Wybrany kanał / konfiguracja wejściowa")
    ax.set_ylim([0.5, 1.05])
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right")
    plt.tight_layout()

    output_dir = SRC_DIR.parent / "wykresy"
    output_dir.mkdir(exist_ok=True)
    plt.savefig(output_dir / "mafaulda_porownanie_osi.png", dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()