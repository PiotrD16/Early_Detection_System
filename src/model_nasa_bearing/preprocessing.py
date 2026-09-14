import pandas as pd
import numpy as np

from scipy.fft import fft
from config import N

def process_single_file(filepath: str) -> np.array:
    """ Wczytuje plik, tnie go na okna i wykonuje FFT """
    try:
        df = pd.read_csv(filepath, sep="\t", header=None)

        signal = df[0].values[:20480]
        windows = signal.reshape(-1, N)

        spectra = []

        for window in windows:
            window_centered = window - np.mean(window)
            y = fft(window_centered)
            amplitude = (2.0 / N) * np.abs(y[:N//2]) # 1024 points as a result
            spectra.append(amplitude)
    
        return np.array(spectra)
    except FileNotFoundError:
        print(f"File could not be found: {filepath}")
        return None
    except Exception as e:
        print(f"An error occurred: {e}")
        return None
    
def load_dataset_from_files(file_list) -> np.array:
    data = []
    for file in file_list:
        single_file_spectrum = process_single_file(file)
        
        if single_file_spectrum is not None:
            data.extend(single_file_spectrum)
    return np.array(data)