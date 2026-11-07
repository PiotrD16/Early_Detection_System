import pandas as pd
import numpy as np

def train_test_split(data: pd.DataFrame):
    """
    Podział danych:
    Tutaj dzielimy to na faze zdrową (0-500 próbek i początek uszkodzenia (~560 do końca))
    - Podaje przygotowany DataFrame i zwraca dwa zbiory: treningowy i testowy
    """

    if data.empty or data is None:
        print("Couldn't load the dataset")
        return None

    train_data = data[10:500]
    test_data = pd.concat((data[560:], data[0:9]), axis=0)

    return train_data, test_data