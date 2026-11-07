import pandas as pd

from train_test_split import crc32_splitter

def train_test_split_by_id(data: pd.DataFrame, test_ratio: float, column: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Podział na zbiory treningowe i testowe dla zbioru MaFaulDa:
    - przyjmuje cały DataFrame i realizuje podział dzięki hashowaniu crc32
    - test_ratio: % udziału zbioru testowego
    - column: kolumna względem której dokonujemy podział danych (dla MaFaulDa najlepiej Path_ID)
    Zwraca:
    - [zbiór_treningowy, zbiór_testowy]
    """

    if data is None or data.empty:
        raise ValueError("Data is empty or it doesn't exist")
    if test_ratio <= 0 or test_ratio >= 1:
        raise ValueError("Test ratio must be in range [0,1]")
    if column is None or not column or column not in data.columns:
        raise ValueError("Column doesn't exist or didn't provide it")

    healthy = data[data["Is_Normal"] == 1]
    anomalies = data[data["Is_Normal"] == 0]

    healthy_set, healthy_test_set = crc32_splitter.split_train_test_by_id(healthy, test_ratio, column)

    test_set = pd.concat([healthy_test_set, anomalies], ignore_index=True)

    return healthy_set, test_set