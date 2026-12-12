from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.fft import rfft, rfftfreq
from scipy.signal import detrend, get_window
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from sklearn.svm import OneClassSVM
import torch
from torch.utils.data import DataLoader, TensorDataset

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from modele.mlp_perceptron import MLP_Architecture
from preprocessing.pipeline import get_pipeline
from przygotowanie_danych.mafaulda_prep import MAFAULDA_ROOT
from train_test_split.crc32_splitter import split_train_test_by_id

FS = 50_000
TARGET_SAMPLES = 131_072
AXES_COLS = ["Underhang_Axial", "Underhang_Radial", "Underhang_Tangential"]


def load_all_mafaulda_3axes() -> pd.DataFrame:
    """Wczytuje cały zbiór MAFAULDA (normal + wszystkie usterki) w jednym przebiegu."""
    if not MAFAULDA_ROOT.exists():
        raise FileNotFoundError(f"Brak folderu MAFAULDA pod ścieżką: {MAFAULDA_ROOT}")

    csv_files = sorted(
        f
        for f in MAFAULDA_ROOT.rglob("*.csv")
        if f.is_file()
        and not any(p.startswith(".") for p in f.relative_to(MAFAULDA_ROOT).parts)
    )
    if not csv_files:
        raise ValueError(f"Nie znaleziono żadnych plików .csv w: {MAFAULDA_ROOT}")

    window = get_window("hann", TARGET_SAMPLES)
    win_scale = 2.0 / window.sum()
    fft_freqs = rfftfreq(TARGET_SAMPLES, d=1.0 / FS)

    rows = []
    errors_logged = 0
    print(f"Wczytywanie {len(csv_files)} plików MAFAULDA (3 osie łożyska underhang)...")

    for f in csv_files:
        try:
            rot_freq = float(f.stem)
        except ValueError:
            continue

        try:
            df_raw = pd.read_csv(
                f,
                sep=",",
                header=None,
                usecols=[1, 2, 3],
                nrows=TARGET_SAMPLES,
            )
            if len(df_raw) < TARGET_SAMPLES:
                continue
            df_raw.columns = AXES_COLS

            rel_path = str(f.relative_to(MAFAULDA_ROOT))
            is_normal = 1 if "normal" in f.relative_to(MAFAULDA_ROOT).parts else 0

            row = {
                "Path_ID": rel_path,
                "Rotation_Frequency": rot_freq,
                "Is_Normal": is_normal,
            }

            for col in AXES_COLS:
                sig = detrend(df_raw[col].to_numpy(dtype=np.float64), type="linear")
                rms = np.sqrt(np.mean(sig**2))
                kurt = stats.kurtosis(sig, fisher=True)
                skew = stats.skew(sig)

                fft_amps = np.abs(rfft(sig * window)) * win_scale
                centroid = np.sum(fft_freqs * fft_amps) / (np.sum(fft_amps) + 1e-6)

                row[f"{col}_RMS"] = float(rms)
                row[f"{col}_Kurtosis"] = float(kurt)
                row[f"{col}_Skewness"] = float(skew)
                row[f"{col}_Freq_Centroid"] = float(centroid)

            rows.append(row)
        except Exception as e:
            if errors_logged < 3:
                print(f"Błąd w pliku {f.name}: {e}")
                errors_logged += 1

    if not rows:
        raise ValueError("Nie udało się przetworzyć żadnego pliku MAFAULDA.")

    return pd.DataFrame(rows)


def evaluate_axis_config(df: pd.DataFrame, config_name: str, feature_cols: list[str]):
    """Dzieli dane bez wycieku (crc32), trenuje i ocenia iForest, OC-SVM oraz MLP na X_test."""
    df_healthy = df[df["Is_Normal"] == 1].sample(frac=1, random_state=42).reset_index(drop=True)
    df_anomaly = df[df["Is_Normal"] == 0].reset_index(drop=True)

    # Podział zdrowych: 70% Train, 15% Val, 15% Test
    n_h = len(df_healthy)
    n_tr = int(n_h * 0.70)
    n_val = int(n_h * 0.15)

    df_train = df_healthy.iloc[:n_tr]
    h_val = df_healthy.iloc[n_tr : n_tr + n_val]
    h_test = df_healthy.iloc[n_tr + n_val :]

    # Podział wszystkich anomalii za pomocą crc32 (30% Val, 70% Test)
    a_val, a_test = split_train_test_by_id(df_anomaly, test_ratio=0.70, column="Path_ID")

    df_val = pd.concat([h_val, a_val], ignore_index=True)
    df_test = pd.concat([h_test, a_test], ignore_index=True)

    y_val = (df_val["Is_Normal"] == 0).astype(int).to_numpy()
    y_test = (df_test["Is_Normal"] == 0).astype(int).to_numpy()

    pipe = get_pipeline()
    X_train = pipe.fit_transform(df_train[feature_cols])
    X_val = pipe.transform(df_val[feature_cols])
    X_test = pipe.transform(df_test[feature_cols])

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
    df_all = load_all_mafaulda_3axes()
    print(f"Załadowano łącznie: {len(df_all)} plików (Zdrowe: {sum(df_all['Is_Normal']==1)}, Usterki: {sum(df_all['Is_Normal']==0)})\n")

    configs = {
        "Tylko Axial": ["Rotation_Frequency", "Underhang_Axial_RMS", "Underhang_Axial_Kurtosis", "Underhang_Axial_Skewness", "Underhang_Axial_Freq_Centroid"],
        "Tylko Radial": ["Rotation_Frequency", "Underhang_Radial_RMS", "Underhang_Radial_Kurtosis", "Underhang_Radial_Skewness", "Underhang_Radial_Freq_Centroid"],
        "Tylko Tangential": ["Rotation_Frequency", "Underhang_Tangential_RMS", "Underhang_Tangential_Kurtosis", "Underhang_Tangential_Skewness", "Underhang_Tangential_Freq_Centroid"],
        "Fuzja 3 osi": ["Rotation_Frequency"] + [f"{ax}_{m}" for ax in AXES_COLS for m in ["RMS", "Kurtosis", "Skewness", "Freq_Centroid"]],
    }

    all_results = []
    for name, cols in configs.items():
        print(f"Testowanie wariantu: {name} ({len(cols)} cech)...")
        all_results.extend(evaluate_axis_config(df_all, name, cols))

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