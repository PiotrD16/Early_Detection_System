import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.impute import SimpleImputer
from scipy.fft import rfft, rfftfreq
import datetime

# Dataset Directory (choose one)
BASE_DIR = Path(__file__).resolve().parent
PATHDIR_TEST1 = BASE_DIR.parent.parent / "datasets" / "Nasa_Bearing" / "1st_test" / "1st_test"
PATHDIR_TEST2 = BASE_DIR.parent.parent / "datasets" / "Nasa_Bearing" / "2nd_test" / "2nd_test"
PATHDIR_TEST3 = BASE_DIR.parent.parent / "datasets" / "Nasa_Bearing" / "3rd_test" / "4th_test" / "txt"

# Signal Params:
Fs = 20_000

def _validate_test_number(no_test: int) -> None:
    if not isinstance(no_test, int) or isinstance(no_test, bool):
        raise TypeError("Parametr 'no_test' musi być liczbą całkowitą (1, 2 lub 3).")
    if no_test not in (1, 2, 3):
        raise ValueError("Parametr 'no_test' musi mieć wartość 1, 2 lub 3.")


def load_data_from_file(filepath: str, no_test: int) -> pd.DataFrame:
    """
        Loads a single file and creates a dataframe for that:
        - Creates labels for the dataframe,
        - Calculates: 
            a) Curtosis,
            b) Round-Mean Square,
            c) Timestamp (from a filename),
            d) FFT and Frequencies for some visualization on a plot in case
        - Creates a DataFrame from readed file and labels,
        - Returns a DataFrame
    """

    _validate_test_number(no_test)

    filepath = Path(filepath)
    try:
        if no_test == 1:
            column_names = ['B1_X', 'B1_Y', 'B2_X', 'B2_Y', 'B3_X', 'B3_Y', 'B4_X', 'B4_Y']

        elif no_test == 2 or no_test == 3:
            column_names = ['B1', 'B2', 'B3', 'B4']

        dataframe_raw = pd.read_csv(filepath, sep='\t', header=None, names=column_names)
        timestamp = datetime.datetime.strptime(filepath.name, "%Y.%m.%d.%H.%M.%S")
        features = {
            "Timestamp": timestamp
        }

        # Dla każdego łożyska liczymy te wszystkie parametry wymienione powyżej
        for col in column_names:
            signal = dataframe_raw[col].values

            features[f"{col}_RMS"] = np.sqrt(np.mean(signal ** 2))
            features[f"{col}_Curtosis"] = pd.Series(signal).kurtosis()

            fft_amps = np.abs(rfft(signal))
            fft_freqs = rfftfreq(len(signal), d=1/Fs)

            features[f'{col}_FFT_Band_Low'] = np.mean(fft_amps[(fft_freqs >= 0) & (fft_freqs < 2000)])
            features[f'{col}_FFT_Band_Mid'] = np.mean(fft_amps[(fft_freqs >= 2000) & (fft_freqs < 5000)])
            features[f'{col}_FFT_Band_High'] = np.mean(fft_amps[(fft_freqs >= 5000) & (fft_freqs <= 10000)])

            features[f"{col}_MAX_AMP"] = np.max(fft_amps)
        return pd.DataFrame([features])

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
    _validate_test_number(no_test)

    list_dataframes: pd.DataFrame = []

    for file in sorted(filepath.iterdir()):

        if file.is_dir() or file.name.startswith('.'):
            continue
        try:
            df = load_data_from_file(file, no_test)
            list_dataframes.append(df)
        except FileNotFoundError as e:
            print(f"File {file} does not exists: {e}")
        except Exception as e:
            print(f"Something unexpected happened: {e}")

    if list_dataframes:
        dataframe = pd.concat(list_dataframes, ignore_index=True)
        return dataframe
    else: 
        return None
