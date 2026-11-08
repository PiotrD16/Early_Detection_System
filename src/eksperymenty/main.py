import numpy as np
import pandas as pd

from train_test_split import nasa_split
from przygotowanie_danych import nasa_bearing_prep
from preprocessing.pipeline import get_pipeline
from modele.tune_isolation_forest import tune_isolation_forest
from modele.isolation_forest import isolation_forest
from przygotowanie_danych.nasa_bearing_prep import PATHDIR_TEST2, get_nasa_data
from przygotowanie_danych.mafaulda_prep import get_mafaulda_data
from przygotowanie_danych.paderborn_prep import get_paderborn_data

MODEL_NAME = "IsolationForest"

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

    best_model, best_params, best_score = tune_isolation_forest(X_train, X_val, y_val)


if __name__ == "__main__":
    dataset = "PADERBORN"
    main(dataset)

