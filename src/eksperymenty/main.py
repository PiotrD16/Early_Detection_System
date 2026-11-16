from modele.tune.tune_1d_cnn import tune_cnn_autoencoder
from modele.tune.tune_mlp_autoencoder import tune_mlp_autoencoder
from modele.tune.tune_ocsvm import tune_oneclass_svm
from preprocessing import pipeline
from przygotowanie_danych.mafaulda_prep import get_mafaulda_data
from przygotowanie_danych.nasa_bearing_prep import get_nasa_data
from przygotowanie_danych.paderborn_prep import get_paderborn_data

MODEL_TYPE = "CNN"  # "CNN" | "MLP" | "OCSVM"


def main(dataset: str):
    print(f"Model {MODEL_TYPE} na zbiorze {dataset}")

    use_fft = True if MODEL_TYPE == "CNN" else False

    if dataset == "NASA":
        no_test, bearing = 2, "B1"
        X_train, X_val, X_test, y_val, y_test = get_nasa_data(
            no_test=no_test, bearing=bearing, use_fft=use_fft
        )
    elif dataset == "MAFAULDA":
        target_col = "Underhang_Axial"
        X_train, X_val, X_test, y_val, y_test = get_mafaulda_data(
            column_name=target_col, use_fft=use_fft
        )
    elif dataset == "PADERBORN":
        X_train, X_val, X_test, y_val, y_test = get_paderborn_data(
            use_fft=use_fft
        )
    else:
        raise ValueError(f"Nieznany dataset: {dataset}")

    pipe = pipeline.get_pipeline()
    X_train = pipe.fit_transform(X_train)
    X_val = pipe.transform(X_val)

    if MODEL_TYPE == "CNN":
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

    print(f"Wynik końcowy dla {dataset} ({MODEL_TYPE}): ROC-AUC = {best_score:.4f}")


if __name__ == "__main__":
    datasets = ["NASA", "MAFAULDA", "PADERBORN"]
    for d in datasets:
        main(d)