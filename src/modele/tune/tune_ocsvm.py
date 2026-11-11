from modele.oneclass_svm import oneclass_svm
import pandas as pd
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import f1_score, roc_curve, auc
import matplotlib.pyplot as plt
import numpy as np

def tune_oneclass_svm(X_train: pd.DataFrame, X_val: pd.DataFrame, y_val: pd.DataFrame):

    parameters = {
        "kernel_type": ["linear", "poly", "rbf", "sigmoid"],
        "gamma": ["scale", "auto"],
        "nu": [0.001, 0.005, 0.007, 0.01, 0.05, 0.1],
    }

    best_score = -1
    best_model = None
    best_params = None

    for params in ParameterGrid(parameters):
        model = oneclass_svm(df=X_train, **params)

        predictions = model.predict(X_val)
        correct = np.where(predictions == -1, 1, 0)
        score = f1_score(y_val, correct, pos_label=1)

        if score > best_score:
            best_score = score
            best_params = params
            best_model = model

    # Rysowanie krzywej ROC i obliczenie jej pola:
    val_scores = -best_model.decision_function(X_val)
    fpr, tpr, tresholds = roc_curve(y_val, val_scores)
    roc_area = auc(fpr, tpr)

    print(f"Otrzymane wyniki:\nPole pod krzywą ROC: {roc_area}\nF1-Score: {best_score}\nNajlepsze parametry: {best_params}")

    plt.figure(figsize=(14, 8))
    plt.title("Wykres krzywej ROC dla najlepszych wyników One-Class SVM")

    plt.plot(fpr, tpr, linewidth=2, color='navy', label='ROC curve (area = %0.2f)' % roc_area)
    plt.plot([0,1 ], [0, 1], 'k:', label="ROC curve of random classifier")
    plt.show()

    return best_model, best_params, best_score