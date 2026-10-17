import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from scipy.io import loadmat
from pathlib import Path

Fs = 64_000

# Path to the dataset:
BASE_DIR = Path(__file__).resolve().parent
PADERBORN_ROOT = BASE_DIR.parent.parent / "datasets" / "Paderborn"

def extract_vibration_from_mat(filepath: Path) -> np.ndarray:
    """
        Extracts the vibration_1 channel from the Paderborn MATLAB structure.
    """
    filepath = Path(filepath)
    file = loadmat(str(filepath))
    main_key = filepath.stem

    if main_key not in file:
        raise ValueError(f"Couldn't find MATLAB variable {main_key!r} in {filepath}")

    data_struct = file[main_key][0, 0]
    channels = np.asarray(data_struct["Y"]).reshape(-1)
    for channel in channels:
        channel_name = str(np.asarray(channel["Name"]).squeeze()).strip().lower()
        if channel_name == "vibration_1":
            vibration_signal = np.asarray(channel["Data"]).reshape(-1)
            if not np.issubdtype(vibration_signal.dtype, np.number):
                raise ValueError(f"Channel 'vibration_1' in {filepath} is not numeric")
            if vibration_signal.size == 0:
                raise ValueError(f"Channel 'vibration_1' in {filepath} is empty")
            return vibration_signal

    raise ValueError(f"Channel 'vibration_1' not found in {filepath}")

def process_single_file(filename: Path):
    """
        Processes one .mat file, calculates Kurtosis, RMS, FFT and applies
        metadata from a filename
    """
    try:
        path = Path(filename)
        signal = extract_vibration_from_mat(path)
        parts = path.stem.split('_')

        features = {
            "Filename": path,
            "Rotation_Speed": parts[0],
            "Torque": parts[1],
            "Force": parts[2],
            "Bearing_State": parts[3]
        }

        features["Kurtosis"] = pd.Series(signal).kurtosis()
        features["RMS"] = np.sqrt(np.mean(signal ** 2))

        fft_amps = np.abs(rfft(signal))
        fft_freqs = rfftfreq(len(signal), d=1/Fs)

        features['Vibration_FFT_Band_Low'] = np.mean(fft_amps[(fft_freqs >= 0) & (fft_freqs < 1500)])
        features['Vibration_FFT_Band_Mid'] = np.mean(fft_amps[(fft_freqs >= 1500) & (fft_freqs < 8000)])
        features['Vibration_FFT_Band_High'] = np.mean(fft_amps[(fft_freqs >= 8000) & (fft_freqs <= 32000)])
        features["Vibration_FFT_MAX"] = np.max(fft_amps)

        return pd.DataFrame([features])

    except Exception as e:
        print(f"Błąd podczas przetwarzania pliku {path.name}: {e}")
        return None

def create_full_dataframe(filepath: Path):
    """
        Creates a complete DataFrame from a normal data (data without any anomalies):
        - Passes a .mat file to 'load_data_from_file',
        - Then concats received DataFrames to 'df' object,
        - Returns complete DataFrame
    """
    if not isinstance(filepath, Path):
        raise TypeError("Parametr 'filepath' musi być obiektem typu pathlib.Path")
    if not filepath.exists():
        raise FileNotFoundError(f"Plik pod ścieżką '{filepath}' nie istnieje.")

    filepath = Path(filepath)

    healthy_folders = [file for file in sorted(filepath.iterdir()) if file.is_dir() and file.name.startswith('K') and not file.name.startswith(('KA', 'KI', 'KB'))]
    df_list = []

    for folder in healthy_folders:
        print(f"Processing {folder} folder...")

        for file in sorted(folder.iterdir()):
            if file.suffix != '.mat':
                continue
            df = process_single_file(file)
            if df is not None:
                df_list.append(df)

    if df_list:
        return pd.concat(df_list, ignore_index=True)
    else:
        return None