import scipy.io
import numpy as np
from scipy.fft import fft
from paderborn_config import N

def process_paderborn_mat(file_path):
    """
    Wczytuje plik .mat z Paderborn, wchodzi w strukturę Y i wyciąga kanał wibracji.
    """
    try:
        mat_data = scipy.io.loadmat(file_path)
        keys = [k for k in mat_data.keys() if not k.startswith('__')]
        if not keys:
            return None
            
        main_struct = mat_data[keys[0]]
        
        # Sprawdzamy czy istnieje pole 'Y' w głównej strukturze
        if 'Y' in main_struct.dtype.names:
            y_struct = main_struct['Y'][0, 0]
            
            # Y ma pola 'Name' oraz 'Data' o wymiarze (1, 7)
            names_array = y_struct['Name'][0]
            data_array = y_struct['Data'][0]
            
            signal = None
            
            # Przechodzimy przez 7 kanałów pomiarowych w poszukiwaniu wibracji
            for i in range(len(names_array)):
                channel_name = str(names_array[i])
                channel_data = data_array[i].flatten()
                
                # Sygnał wibracji w Paderborn ma zazwyczaj najwięcej próbek (np. 250k lub więcej) 
                # albo w nazwie ma coś związanego z wibracjami / acceleration / 336C04
                if channel_data.size > 200000:
                    # Sprawdzamy czy to na pewno wibracje (często nazwa to np. 'vibration' lub sygnał z czujnika 336C04)
                    signal = channel_data
                    break
            
            if signal is None:
                # Fallback: bierzemy najdłuższy dostępny kanał w Y
                max_size = 0
                for i in range(len(data_array)):
                    candidate = data_array[i].flatten()
                    if candidate.size > max_size:
                        max_size = candidate.size
                        signal = candidate

            if signal is not None and signal.size > 10000:
                # Tniemy sygnał na okna o rozmiarze N (2048)
                num_windows = len(signal) // N
                if num_windows > 0:
                    signal = signal[:num_windows * N]
                    windows = signal.reshape(-1, N)
                    
                    spectra = []
                    for window in windows:
                        window_centered = window - np.mean(window)
                        y = fft(window_centered)
                        amps = (2.0 / N) * np.abs(y[:N//2])

                        if np.sum(amps) > 0:
                            amps = amps/ np.sum(amps)

                        spectra.append(amps)
                        
                    return np.array(spectra)
                    
        print(f"Nie znaleziono sygnału wibracji w pliku: {file_path.name}")
        return None
        
    except Exception as e:
        print(f"Błąd przy odczycie pliku .mat {file_path.name}: {e}")
        return None

def load_multiple_healthy_folders(root_dir, folder_prefixes=["K001", "K002", "K003", "K004", "K005", "K006"]):
    """Ładuje dane ze wszystkich wskazanych zdrowych folderów K."""
    all_data = []
    
    for prefix in folder_prefixes:
        folder_path = root_dir / prefix
        if folder_path.exists():
            print(f"Sprawdzam folder: {folder_path}")
            files = sorted([f for f in folder_path.glob("**/*.mat") if f.is_file()])
            print(f" -> Znaleziono plików .mat: {len(files)}")
            
            for f in files:
                spectra = process_paderborn_mat(f)
                if spectra is not None:
                    all_data.extend(spectra)
        else:
            print(f"Uwaga: Folder {folder_path} nie istnieje!")
            
    print(f"Łącznie pomyślnie wczytano okien widm z Paderborn: {len(all_data)}")
    return np.array(all_data)