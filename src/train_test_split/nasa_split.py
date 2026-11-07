import pandas as pd

def train_test_split(data: pd.DataFrame, num: int = 350) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Podział danych:
    Tutaj dzielimy to na faze zdrową (0-500 próbek i początek uszkodzenia (~560 do końca))
    - Podaje przygotowany DataFrame i zwraca dwa zbiory: treningowy i testowy
    - num: ile plików do danych treningowych
    """

    if data is None or data.empty:
        print("Couldn't load the dataset")
        raise (ValueError("Couldn't load the dataset"))

    sorted_data = data.sort_values(by=["Timestamp"]).reset_index(drop=True)

    train_data = sorted_data.iloc[:num]
    test_data = sorted_data.iloc[num:]

    return train_data, test_data