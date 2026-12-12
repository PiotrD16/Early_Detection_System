import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterGrid

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from modele.isolation_forest import isolation_forest
from modele.tune.tune_1d_cnn import tune_cnn_autoencoder
from modele.tune.tune_2d_cnn import tune_cnn_2d_autoencoder
from modele.tune.tune_lstm import tune_lstm
from modele.tune.tune_mlp_autoencoder import tune_mlp_autoencoder
from modele.tune.tune_ocsvm import tune_oneclass_svm
from przygotowanie_danych.mafaulda_prep import (
    get_mafaulda_data,
    get_mafaulda_lstm_data,
    get_mafaulda_stft_data,
)
from przygotowanie_danych.nasa_bearing_prep import (
    get_nasa_data,
    get_nasa_lstm_data,
    get_nasa_stft_data,
)
from przygotowanie_danych.paderborn_prep import (
    get_paderborn_data,
    get_paderborn_lstm_data,
    get_paderborn_stft_data,
)

MODEL_TYPES = ("IFOREST", "OCSVM", "MLP", "CNN", "CNN_2D", "LSTM")
DATASETS = ("NASA", "MAFAULDA", "PADERBORN")
CONFIG_PATH = Path(__file__).with_name("best_model_params.json")
MODEL_CONFIG_NAMES = {
    "IFOREST": "iForest",
    "OCSVM": "OC-SVM",
    "MLP": "MLP",
    "CNN": "1D-CNN",
    "CNN_2D": "2D-CNN",
    "LSTM": "LSTM",
}


def _load_data(dataset: str, model_type: str):
    if model_type == "CNN_2D":
        getter = {
            "NASA": lambda: get_nasa_stft_data(no_test=2, bearing="B1"),
            "MAFAULDA": get_mafaulda_stft_data,
            "PADERBORN": get_paderborn_stft_data,
        }[dataset]
    elif model_type == "LSTM":
        getter = {
            "NASA": lambda: get_nasa_lstm_data(no_test=2, bearing="B1"),
            "MAFAULDA": get_mafaulda_lstm_data,
            "PADERBORN": get_paderborn_lstm_data,
        }[dataset]
    else:
        use_ses = model_type == "CNN"
        getter = {
            "NASA": lambda: get_nasa_data(
                no_test=2, bearing="B1", use_fft=use_ses
            ),
            "MAFAULDA": lambda: get_mafaulda_data(use_fft=use_ses),
            "PADERBORN": lambda: get_paderborn_data(use_fft=use_ses),
        }[dataset]
    return getter()


def _tune_iforest(X_train, X_val, y_val):
    best_score = -np.inf
    best_params = None
    for params in ParameterGrid(
        {"contamination": [0.01, 0.05, 0.1, 0.2], "n_estimators": [50, 100, 200]}
    ):
        model = isolation_forest(X_train, **params)
        score = roc_auc_score(y_val, -model.score_samples(X_val))
        if score > best_score:
            best_score, best_params = score, params
    return best_params, best_score


def _store_params(dataset: str, model_type: str, params: dict):
    existing = {}
    if CONFIG_PATH.exists():
        with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
            existing = json.load(config_file)
    model_params = dict(params)
    if "learning_rate" in model_params:
        model_params["lr"] = model_params.pop("learning_rate")
    existing.setdefault(dataset, {})[MODEL_CONFIG_NAMES[model_type]] = model_params
    with CONFIG_PATH.open("w", encoding="utf-8") as config_file:
        json.dump(existing, config_file, indent=2)


def tune(dataset: str, model_type: str, n_trials: int = 15):
    if dataset not in DATASETS or model_type not in MODEL_TYPES:
        raise ValueError(f"Nieobsługiwany zbiór lub model: {dataset}, {model_type}")
    print(f"\nSTART: {model_type} na zbiorze {dataset}")
    X_train, X_val, _, y_val, _ = _load_data(dataset, model_type)
    print(f"Dane gotowe! Kształt próbki: {X_train.shape[1:]}")

    if model_type == "IFOREST":
        best_params, best_score = _tune_iforest(X_train, X_val, y_val)
    elif model_type == "OCSVM":
        _, best_params, best_score = tune_oneclass_svm(X_train, X_val, y_val)
    elif model_type == "MLP":
        best_params, best_score = tune_mlp_autoencoder(
            X_train, X_val, y_val, trials=n_trials
        )
    elif model_type == "CNN":
        best_params, best_score = tune_cnn_autoencoder(
            X_train, X_val, y_val, n_trials=n_trials
        )
    elif model_type == "CNN_2D":
        best_params, best_score = tune_cnn_2d_autoencoder(
            X_train, X_val, y_val, n_trials=n_trials
        )
    else:
        best_params, best_score = tune_lstm(
            X_train, X_val, y_val, n_trials=n_trials
        )

    _store_params(dataset, model_type, best_params)
    print(f"\nWynik końcowy dla {dataset} ({model_type}): ROC-AUC = {best_score:.4f}")
    print(f"Zapisano parametry: {CONFIG_PATH}")


def main():
    parser = argparse.ArgumentParser(
        description="Optuna/ParameterGrid dla modeli wykrywania anomalii."
    )
    parser.add_argument("--dataset", choices=DATASETS, action="append")
    parser.add_argument("--model", choices=(*MODEL_TYPES, "ALL"), default="ALL")
    parser.add_argument("--trials", type=int, default=15)
    args = parser.parse_args()
    datasets = args.dataset or list(DATASETS)
    models = MODEL_TYPES if args.model == "ALL" else (args.model,)
    for dataset in datasets:
        for model_type in models:
            tune(dataset, model_type, n_trials=args.trials)


if __name__ == "__main__":
    main()
