import scipy.io
import numpy as np
from scipy.fft import fft
from paderborn_config import N

def process_paderborn_mat(file_path):
    """
    Wczytuje plik .mat z Paderborn i znajduje największą tablicę numeryczną (wibracje 64kHz),
    przeszukując rekurencyjnie całą zawartość pliku (ignorując nazwy pól).
    """
    try:
        # Wczytanie pliku .mat
        mat_data = scipy.io.loadmat(file_path, struct_as_record=False, squeeze_me=True)
        
        signal = None
        max_len = 0

        def recursive_search(obj):
            nonlocal signal, max_len
            if isinstance(obj, np.ndarray):
                if obj.dtype.kind in ('O', 'V'): # Jeśli to struktura lub tablica obiektów
                    for item in obj.ravel():
                        recursive_search(item)
                elif np.issubdtype(obj.dtype, np.number): # Jeśli to tablica liczb
                    flat = obj.ravel()
                    # Sygnał wibracji w Paderborn ma zazwyczaj 250 000+ próbek
                    if len(flat) > max_len and len(flat) > 100000:
                        signal = flat
                        max_len = len(flat)
            elif hasattr(obj, '_fieldnames'): # Struktura MATLABa
                for f in obj._fieldnames:
                    try:
                        recursive_search(getattr(obj, f))
                    except:
                        pass
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    recursive_search(item)

        # Przeszukujemy wszystkie klucze w pliku .mat
        for k, v in mat_data.items():
            if not k.startswith('_'):
                recursive_search(v)

        if signal is not None:
            # Tniemy sygnał na okna o rozmiarze N (2048)
            num_windows = len(signal) // N
            if num_windows > 0:
                signal = signal[:num_windows * N]
                windows = signal.reshape(-1, N)
                
                spectra = []
                for window in windows:
                    window_centered = window - np.mean(window)
                    y = fft(window_centered)
                    amps = (2.0 / N) * np.abs(y[:N//2]) # 1024 punkty widma
                    spectra.append(amps)
                    
                return np.array(spectra)
                
        print(f"Nie znaleziono sygnału w pliku: {file_path.name}")
        return None
        
    except Exception as e:
        print(f"Błąd przy odczycie pliku .mat {file_path.name}: {e}")
        return None

def load_paderborn_folder(folder_path, max_files=20):
    """Ładuje dane z wybranego folderu Paderborn (np. K001 albo KA01)."""
    files = sorted([f for f in folder_path.glob("**/*.mat") if f.is_file()])
    if max_files:
        files = files[:max_files]
        
    all_data = []
    for f in files:
        spectra = process_paderborn_mat(f)
        if spectra is not None and spectra.size > 0:
            all_data.extend(spectra)
            
    return np.array(all_data) if all_data else np.array([])