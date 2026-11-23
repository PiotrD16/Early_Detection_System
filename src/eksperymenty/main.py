from modele.tune.tune_1d_cnn import tune_cnn_autoencoder
from modele.tune.tune_2d_cnn import tune_cnn_2d_autoencoder
from modele.tune.tune_lstm import tune_lstm
from modele.tune.tune_mlp_autoencoder import tune_mlp_autoencoder
from modele.tune.tune_ocsvm import tune_oneclass_svm
from preprocessing import pipeline
from przygotowanie_danych.mafaulda_prep import (
    get_mafaulda_data,
    get_mafaulda_stft_data,
)
from przygotowanie_danych.nasa_bearing_prep import (
    get_nasa_data,
    get_nasa_stft_data,
)
from przygotowanie_danych.paderborn_prep import (
    get_paderborn_data,
    get_paderborn_stft_data,
)

# Model: "LSTM" | "CNN_2D" | "CNN" | "MLP" | "OCSVM"
MODEL_TYPE = "LSTM"


def main(dataset: str):
    print(f"\n   START: Model {MODEL_TYPE} na zbiorze {dataset}")

    if MODEL_TYPE in ("CNN_2D", "LSTM"):
        if dataset == "NASA":
            X_train, X_val, X_test, y_val, y_test = get_nasa_stft_data(
                no_test=2, bearing="B1"
            )
        elif dataset == "MAFAULDA":
            X_train, X_val, X_test, y_val, y_test = get_mafaulda_stft_data(
                column_name="Underhang_Axial"
            )
        elif dataset == "PADERBORN":
            X_train, X_val, X_test, y_val, y_test = get_paderborn_stft_data()

    else:
        use_fft = True if MODEL_TYPE == "CNN" else False

        if dataset == "NASA":
            X_train, X_val, X_test, y_val, y_test = get_nasa_data(
                no_test=2, bearing="B1", use_fft=use_fft
            )
        elif dataset == "MAFAULDA":
            X_train, X_val, X_test, y_val, y_test = get_mafaulda_data(
                column_name="Underhang_Axial", use_fft=use_fft
            )
        elif dataset == "PADERBORN":
            X_train, X_val, X_test, y_val, y_test = get_paderborn_data(
                use_fft=use_fft
            )

        if not use_fft:
            pipe = pipeline.get_pipeline()
            X_train = pipe.fit_transform(X_train)
            X_val = pipe.transform(X_val)
            X_test = pipe.transform(X_test)

    print(f"Dane gotowe! Kształt próbki: {X_train.shape[1:]}")

    if MODEL_TYPE == "CNN_2D":
        best_params, best_score = tune_cnn_2d_autoencoder(
            X_train, X_val, y_val, n_trials=15
        )
    elif MODEL_TYPE == "CNN":
        best_params, best_score = tune_cnn_autoencoder(
            X_train, X_val, y_val, n_trials=15
        )
    elif MODEL_TYPE == "MLP":
        best_params, best_score = tune_mlp_autoencoder(
            X_train, X_val, y_val, trials=15
        )
    elif MODEL_TYPE == "OCSVM":
        best_model, best_params, best_score = tune_oneclass_svm(
            X_train, X_val, y_val
        )
    elif MODEL_TYPE == "LSTM":
        best_params, best_score = tune_lstm(
            X_train, X_val, y_val, n_trials=15
        )

    print(
        f"\n>>> Wynik końcowy dla {dataset} ({MODEL_TYPE}): ROC-AUC = {best_score:.4f}"
    )

if __name__ == "__main__":
    datasets = ["NASA", "MAFAULDA", "PADERBORN"]
    for d in datasets:
        main(d)