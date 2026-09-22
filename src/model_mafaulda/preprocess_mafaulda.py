import pandas as pd
import numpy as np
from scipy.fft import fft
from mafaulda_config import N

def process_mafaulda_file(file_path, sensor_col=2):
    """
    Wczytuje plik CSV z MaFaulDa.
    sensor_col: 
      1 = Tacho
      2 = Underhang osiowy
      3 = Underhang radialny (IDEALNY DO IMBALANCE!)
      4 = Underhang tangencjalny
      5-7 = Overhang
      8 = Mikrofon
    """
    try:
        df = pd.read_csv(file_path, header=None)
        
        signal = df[sensor_col - 1].values 
        
        num_windows = len(signal) // N
        signal = signal[:num_windows * N]
        windows = signal.reshape(-1, N)
        
        spectra = []
        for window in windows:
            window_centered = window - np.mean(window)
            y = fft(window_centered)
            amps = (2.0 / N) * np.abs(y[:N//2])
            spectra.append(amps)
            
        return np.array(spectra)
    except Exception as e:
        print(f"Błąd w pliku {file_path.name}: {e}")
        return None

def load_mafaulda_folder(folder_path, max_files=100):
    """Loads certain amount of files from directories."""
    files = sorted([f for f in folder_path.glob("**/*.csv") if f.is_file()])
    
    # Files are huge so we take only part of them
    if max_files:
        files = files[:max_files]
        
    data = []
    for f in files:
        spectra = process_mafaulda_file(f)
        if spectra is not None:
            data.extend(spectra)
            
    return np.array(data)