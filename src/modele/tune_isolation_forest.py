import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
import numpy as np

def tune_isolation_forest(X_train: pd.DataFrame, X_val: pd.DataFrame, y_val: pd.DataFrame):

    """
    Dobiera optymalne hiperparametry dla IsolationForest:
    - contamination,
    - n_estimators,
    - n_jobs
    """

    parameters = {
        "contamination": [0.001, 0.005, 0.01, 0.05, 0.1],
        "n_estimators": [10, 20, 40, 50, 75, 90, 100, 150, 200, 250, 300],
        "random_state": [42]
    }

    best_score = -1
    best_params = None
    best_model = None

    for params in ParameterGrid(parameters):
        model = IsolationForest(**params, n_jobs=-1)
        model.fit(X_train)

        preds = model.predict(X_val)    # -1: anomaly, 0: healthy
        binary_preds = np.where(preds == -1, 1, 0)

        score = f1_score(y_val, binary_preds, pos_label=1)

        if score > best_score:
            best_score = score
            best_params = params
            best_model = model

    print(f"Najlepsze parametry i F1-score: {best_params}\n{best_score}")

    return best_model, best_params