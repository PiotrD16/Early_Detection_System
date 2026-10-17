import numpy as np
import pandas as pd
from pathlib import Path
from scipy.fft import rfft, rfftfreq

# All necessary filepaths
BASE_DIR = Path(__file__).resolve().parent
MAFAULDA_ROOT = BASE_DIR.parent.parent / "datasets" / "MaFaulDa" / "mafaulda"
NORMAL_DIR = MAFAULDA_ROOT / "normal"

# Extra paths with various anomalies for testing purposes
IMBALANCE_DIR = MAFAULDA_ROOT / "imbalance"
MISALIGNMENT_H_DIR = MAFAULDA_ROOT / "horizontal-misalignment"
UNDERHANG_DIR = MAFAULDA_ROOT / "underhang"
OVERHANG_DIR = MAFAULDA_ROOT / "overhang"

# Signal params:
Fs = 50_000

def process_single_file(filepath: Path) -> pd.DataFrame:
    """
        Loads a single file and created a dataframe for that:
        - Creates labels for the dataframe,
        - Extracts only necessary columns (column 1 and 8 has data from microphone and tachometer so it is not necessary)
        - Calculates: 
            a) Curtosis,
            b) Round-Mean Square,
            c) Timestamp (from a filename),
            d) FFT and Frequencies for some visualization on a plot in case
        - Creates a DataFrame from readed file and labels,
        - Returns a DataFrame
    """

    filepath = Path(filepath)
    used_column_indices = [1, 2, 3, 4, 5, 6]
    column_names = ['Underhang_Axial', 'Underhang_Radial', 'Underhang_Tangential', 'Overhang_Axial', 'Overhang_Radial', 'Overhang_Tangential']

    dataframe_raw = pd.read_csv(filepath, sep=',', header=None, usecols=used_column_indices, names=column_names)

    features = {"Filename": filepath.name}

    for column in column_names:
        signal = dataframe_raw[column].values

        features[f"{column}_Kurtosis"] = pd.Series(signal).kurtosis()
        features[f"{column}_RMS"] = np.sqrt(np.mean(signal ** 2))

        fft_amps = np.abs(rfft(signal))
        fft_freqs = rfftfreq(len(signal), d=1/Fs)

        features[f'{column}_FFT_Band_Low'] = np.mean(fft_amps[(fft_freqs >= 0) & (fft_freqs < 2000)])
        features[f'{column}_FFT_Band_Mid'] = np.mean(fft_amps[(fft_freqs >= 2000) & (fft_freqs < 8000)])
        features[f'{column}_FFT_Band_High'] = np.mean(fft_amps[(fft_freqs >= 8000) & (fft_freqs <= 25000)])

        features[f"{column}_FFT_MAX"] = np.max(fft_amps)

    return pd.DataFrame([features])

def create_full_dataframe(filepath: Path) -> pd.DataFrame:
    """
        Creates a complete DataFrame from a normal data (data without any anomalies):
        - Passes a textfile to 'load_data_from_file',
        - Then concats received DataFrames to 'df' object,
        - Returns complete DataFrame
    """
    if not isinstance(filepath, Path):
        raise TypeError("Parametr 'filepath' musi być obiektem typu pathlib.Path")
    if not filepath.exists():
        raise FileNotFoundError(f"Plik pod ścieżką '{filepath}' nie istnieje.")

    df_list = []

    csv_files = sorted(
        file
        for file in filepath.rglob('*.csv')
        if file.is_file()
        and not any(part.startswith('.') for part in file.relative_to(filepath).parts)
    )
    for file in csv_files:
        try:
            df = process_single_file(file)
            df_list.append(df)
        except FileNotFoundError as e:
            print(f"File {file} was not found: {e}")
        except Exception as e:
            print(f"Something unexpected happened: {e}")

    if df_list:
        return pd.concat(df_list, ignore_index=True)
    else: 
        return None