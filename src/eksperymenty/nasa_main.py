import numpy as np
import pandas as pd

from train_test_split import nasa_split
from przygotowanie_danych import nasa_bearing_prep
from preprocessing.pipeline import get_pipeline
from modele import isolation_forest, tune_isolation_forest
from przygotowanie_danych.nasa_bearing_prep import PATHDIR_TEST2

def main():
    """
    Pełny potok przetwarzania danych dla zbioru NASA Bearing dataset:
    - Pobranie danych,
    - Przygotowanie danych,
    - Podział na zbiór treningowy i testowy,
    - Uczenie modelu
    """
    no_test = 2
    bearing = "B1"

    features = [
        f"{bearing}_RMS",
        f"{bearing}_Kurtosis",
        f"{bearing}_Skewness",
        f"{bearing}_Freq_Centroid",
    ]

    dataset: pd.DataFrame = nasa_bearing_prep.create_full_dataset_for_bearing(PATHDIR_TEST2, no_test, bearing)[0]

    dataset = dataset.sort_values(by="Timestamp").reset_index(drop=True)

    # Tutaj używam osobnego podzialu danych zeby sobie stworzyc Zbiór danych dla doboru hiperparametrów
    x_train = dataset[0:350].copy()
    x_val = dataset[350:600].copy()
    x_test = dataset[600:].copy()

    y_train = (x_train.index >= 530).astype(int)
    y_val = (x_val.index >= 530).astype(int)
    y_test = (x_test.index >= 530).astype(int)

    # Tworzenie pipeline
    pipeline = get_pipeline()

    X_train = pipeline.fit_transform(x_train[features])
    X_val = pipeline.transform(x_val[features])
    X_test = pipeline.transform(x_test[features])

    best_model, best_params, best_score = tune_isolation_forest.tune_isolation_forest(X_train=X_train, X_val=X_val, y_val=y_val)

    print(f"Best params: {best_params}")
    print(f"Best score: {best_score}")

if __name__ == "__main__":
    main()