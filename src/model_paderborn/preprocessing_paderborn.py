import scipy.io
import numpy as np
from scipy.fft import fft
from paderborn_config import N

def process_paderborn_mat(file_path):
    try:
        mat_data = scipy.io.loadmat(file_path, struct_as_record=False, squeeze_me=True)
        signal = None
        max_len = 0

        # ... (Twoja niezmieniona funkcja recursive_search) ...
        def recursive_search(obj):
            nonlocal signal, max_len
            if isinstance(obj, np.ndarray):
                if obj.dtype.kind in ('O', 'V'): 
                    for item in obj.ravel(): recursive_search(item)
                elif np.issubdtype(obj.dtype, np.number): 
                    flat = obj.ravel()
                    if len(flat) > max_len and len(flat) > 100000:
                        signal = flat
                        max_len = len(flat)
            elif hasattr(obj, '_fieldnames'): 
                for f in obj._fieldnames:
                    try: recursive_search(getattr(obj, f))
                    except: pass
            elif isinstance(obj, (list, tuple)):
                for item in obj: recursive_search(item)

        for k, v in mat_data.items():
            if not k.startswith('_'): recursive_search(v)

        if signal is not None:
            num_windows = len(signal) // N
            if num_windows > 0:
                signal = signal[:num_windows * N]
                windows = signal.reshape(-1, N)
                
                band_features = []
                for window in windows:
                    # 1. Usuwamy składową stałą i liczymy FFT
                    window_centered = window - np.mean(window)
                    y = fft(window_centered)
                    amps = (2.0 / N) * np.abs(y[:N//2]) # 1024 prążki
                    
                    # 2. Dzielimy 1024 prążki na 8 równych pasm po 128 prążków każde
                    bands = np.array_split(amps, 8)
                    
                    # 3. Liczymy energię (RMS) dla każdego z 8 pasm
                    rms_per_band = [np.sqrt(np.mean(band**2)) for band in bands]
                    band_features.append(rms_per_band)
                    
                return np.array(band_features) # Macierz [liczba_okien, 8]
        return None
    except Exception as e:
        return None

def load_paderborn_folder(folder_path, max_files=20):
    files = sorted([f for f in folder_path.glob("**/*.mat") if f.is_file()])
    if max_files: files = files[:max_files]
    all_data = []
    for f in files:
        features = process_paderborn_mat(f)
        if features is not None and features.size > 0: all_data.extend(features)
    return np.array(all_data) if all_data else np.array([])
