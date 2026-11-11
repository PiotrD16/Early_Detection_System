from modele.tune.tune_mlp_autoencoder import tune_mlp_autoencoder
from przygotowanie_danych.nasa_bearing_prep import get_nasa_data
from przygotowanie_danych.mafaulda_prep import get_mafaulda_data
from przygotowanie_danych.paderborn_prep import get_paderborn_data
from modele.tune.tune_ocsvm import tune_oneclass_svm

def main(dataset: str):

    if dataset is None:
        dataset = "NASA"

    if dataset == "NASA":
        no_test, bearing = 2, "B1"
        X_train, X_val, X_test, y_val, y_test = get_nasa_data( no_test=no_test, bearing=bearing)
    elif dataset == "MAFAULDA":
        target_col = "Underhang_Axial"
        X_train, X_val, X_test, y_val, y_test = get_mafaulda_data(column_name=target_col)
    elif dataset == "PADERBORN":
        X_train, X_val, X_test, y_val, y_test = get_paderborn_data()
    else:
        raise ValueError(f"Nieznany dataset: {dataset}. Wybierz NASA, MAFAULDA lub PADERBORN.")

    #best_model, best_params, best_score = tune_oneclass_svm(X_train, X_val, y_val)
    best_params, best_score = tune_mlp_autoencoder(X_train, X_val, y_val)

if __name__ == "__main__":
    datasets = ["NASA", "MAFAULDA", "PADERBORN"]
    for i in datasets:
        main(i)

