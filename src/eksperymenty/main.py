import numpy as np
import pandas as pd

from train_test_split import nasa_split
from przygotowanie_danych import nasa_bearing_prep
from preprocessing.pipeline import get_pipeline
from modele import isolation_forest, tune_isolation_forest
from przygotowanie_danych.nasa_bearing_prep import PATHDIR_TEST2, get_nasa_data
from przygotowanie_danych import mafaulda_prep, paderborn_prep

# Zmienić na MAFAULDA, PADERBORN lub NASA
DATASET = "NASA"
MODEL_NAME = "IsolationForest"

def main():
    if DATASET == "NASA":
        no_test, bearing, target_col = 2, "B1", "Timestamp"
        X_train, X_val, X_test, y_val, y_test = get_nasa_data(no_test=no_test, bearing=bearing, target_col=target_col)

if __name__ == "__main__":
    main()