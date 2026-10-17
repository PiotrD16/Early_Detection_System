import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.impute import SimpleImputer

# Dataset Directory (choose one)
BASE_DIR = Path(__file__).resolve().parent
PATHDIR_TEST1 = BASE_DIR.parent.parent / "datasets" / "Nasa_Bearing" / "1st_test" / "1st_test"
PATHDIR_TEST2 = BASE_DIR.parent.parent / "datasets" / "Nasa_Bearing" / "2nd_test" / "2nd_test"
PATHDIR_TEST3 = BASE_DIR.parent.parent / "datasets" / "Nasa_Bearing" / "3rd_test" / "4th_test" / "txt"


def load_data_from_file(filepath: str, no_test: int) -> pd.DataFrame:
    """
        Loads a single file and created a dataframe for that:
        - Creates labels for the dataframe,
        - Creates a DataFrame from readed file and labels
        - Returns a DataFrame
    """
    try:
        if no_test == 1:
            column_names = ['B1_X', 'B1_Y', 'B2_X', 'B2_Y', 'B3_X', 'B3_Y', 'B4_X', 'B4_Y']

        elif no_test == 2 or no_test == 3:
            column_names = ['B1', 'B2', 'B3', 'B4']

        dataframe = pd.read_csv(filepath, sep='\t', header=None, names=column_names)
        return dataframe

    except Exception as e:
        print(f"Something went wrong: {e}")


def create_full_dataframe(filepath: Path, no_test: int) -> pd.DataFrame:
    """
        Creates a complete DataFrame for a specific test number:
        - Passes a textfile to 'load_data_from_file',
        - Then concats received DataFrames to 'df' object,
        - Returns complete DataFrame for a specific test
    """
    if not isinstance(filepath, Path):
        raise TypeError("Parametr 'filepath' musi być obiektem typu pathlib.Path")
    if not filepath.exists():
        raise FileNotFoundError(f"Plik pod ścieżką '{filepath}' nie istnieje.")
    if not isinstance(no_test, int) or isinstance(no_test, bool):
        raise TypeError("Parametr 'no_test' musi być liczbą całkowitą (1, 2 lub 3).")
    if no_test < 0:
        raise ValueError("Parametr 'no_test' nie może być liczbą ujemną (Dozwolone wartosci: 1, 2 lub 3).")

    list_dataframes: pd.DataFrame = []

    for file in filepath.iterdir():

        if file.is_dir() or file.name.startswith('.'):
            continue
        try:
            df = load_data_from_file(file, no_test)
            list_dataframes.append(df)
        except FileNotFoundError as e:
            print(f"File {file} does not exists: {e}")

    if list_dataframes:
        dataframe = pd.concat(list_dataframes, ignore_index=True)
        return dataframe
    else: 
        return None
