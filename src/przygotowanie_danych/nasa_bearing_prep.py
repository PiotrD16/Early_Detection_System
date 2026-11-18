import pandas as pd
import numpy as np
from pathlib import Path
from scipy.fft import rfft, rfftfreq
from scipy.signal import get_window, detrend
import datetime
from scipy import stats
from preprocessing.pipeline import get_pipeline

Fs = 20_000

BASE_DIR = Path(__file__).resolve().parent
PATHDIR_TEST1 = BASE_DIR.parent.parent / "datasets" / "Nasa_Bearing" / "1st_test" / "1st_test"
PATHDIR_TEST2 = BASE_DIR.parent.parent / "datasets" / "Nasa_Bearing" / "2nd_test" / "2nd_test"
PATHDIR_TEST3 = BASE_DIR.parent.parent / "datasets" / "Nasa_Bearing" / "3rd_test" / "4th_test" / "txt"


def _validate_test_number(no_test: int) -> None:
    if not isinstance(no_test, int) or isinstance(no_test, bool):
        raise TypeError("Parametr 'no_test' musi być liczbą całkowitą (1, 2 lub 3).")
    if no_test not in (1, 2, 3):
        raise ValueError("Parametr 'no_test' musi mieć wartość 1, 2 lub 3.")

def load_data_from_file(filepath: Path, no_test: int, target_col: str):
    """
    Ładuje pojedynczy plik i wylicza cechy oraz FFT dla WYBRANEJ kolumny/łożyska (target_col).
    Zwraca: pd.DataFrame (z cechami), np.array (amplitudy FFT), np.array (częstotliwości)
    """
    _validate_test_number(no_test)
    filepath = Path(filepath)
    
    if no_test == 1:
        column_names = ['B1_X', 'B1_Y', 'B2_X', 'B2_Y', 'B3_X', 'B3_Y', 'B4_X', 'B4_Y']
    elif no_test in (2, 3):
        column_names = ['B1', 'B2', 'B3', 'B4']

    if target_col not in column_names:
        raise ValueError(f"Kolumna '{target_col}' nie występuje w teście nr {no_test}. Wybierz z: {column_names}")

    try:
        dataframe_raw = pd.read_csv(filepath, sep='\t', header=None, names=column_names, usecols=[target_col])
        timestamp = datetime.datetime.strptime(filepath.name, "%Y.%m.%d.%H.%M.%S")
        
        # Pobieramy sygnał tylko dla interesującego nas łożyska
        signal = dataframe_raw[target_col].to_numpy(dtype=np.float64)
        signal = detrend(signal, type='linear')

        # Nakldanie okna Hanna
        window = get_window('hann', len(signal))

        # Obliczanie cech czasowych
        RMS = np.sqrt(np.mean(signal ** 2))
        max_amp = np.max(np.abs(signal))
        mean_abs_value = np.mean(np.abs(signal))
        shape_factor = RMS / (mean_abs_value + 1e-6)
        mianownik_do_margin_factor = np.mean(np.sqrt(np.abs(signal))) ** 2
        
        features = {
            "Timestamp": timestamp,
            f"{target_col}_RMS": RMS,
            f"{target_col}_Kurtosis": stats.kurtosis(signal, fisher=True), # excess kurtosis (subtracts 3 from a result)
            f"{target_col}_Skewness": stats.skew(signal),
            f"{target_col}_Max_Amp": max_amp,
            f"{target_col}_Crest_Factor": max_amp / (RMS + 1e-6),
            f"{target_col}_Shape_Factor": shape_factor,
            f"{target_col}_Margin_Factor": max_amp / (mianownik_do_margin_factor + 1e-6)
        }

        # Obliczanie FFT - widmo amplitudowe (jednostronne), jednostka = jednostka sygnału
        fft_amps = np.abs(rfft(window * signal))
        # fft_amps sa znieksztalcone przed okno Hanna wiec do wykresu warto je przeskalowac:
        fft_amps *= 2 / window.sum() # normalizacja aby wysokosc piku na wykresie odpowiadala rzeczywistej amplitudzie
        fft_freqs = rfftfreq(len(signal), d=1/Fs)

        # Obliczanie wskaźników widmowych
        frequency_centroid = np.sum(fft_freqs * fft_amps) / (np.sum(fft_amps) + 1e-6)
        frequency_rms = np.sqrt(np.sum((fft_freqs ** 2) * fft_amps) / (np.sum(fft_amps) + 1e-6))

        features[f"{target_col}_Freq_Centroid"] = frequency_centroid
        features[f"{target_col}_Freq_RMS"] = frequency_rms

        return features, fft_amps, fft_freqs

    except Exception as e:
        print(f"Błąd w pliku {filepath.name}: {e}")
        return None, None, None


def create_full_dataset_for_bearing(filepath: Path, no_test: int, target_col: str):
    """
    Tworzy kompletny zestaw danych dla konkretnego łożyska na przestrzeni całego testu.
    Zwraca: 
        - dataframe_features (zbiorcza tabela cech ze wszystkich plików)
        - spectrogram_matrix (macierz 2D amplitud FFT o kształcie [liczba_częstotliwości, liczba_plików])
        - frequencies (wektor opisujący oś częstotliwości w Hz)
    """
    if not isinstance(filepath, Path):
        raise TypeError("Parametr 'filepath' musi być obiektem typu pathlib.Path")
    if not filepath.exists():
        raise FileNotFoundError(f"Plik pod ścieżką '{filepath}' nie istnieje.")
    _validate_test_number(no_test)

    list_features = []
    list_fft_amps = []
    frequencies = None
    expected_len = None

    for file in sorted(filepath.iterdir()):
        if file.is_dir() or file.name.startswith('.'):
            continue
        try:
            features, amps, freqs = load_data_from_file(file, no_test, target_col)
            
            if features is not None:
                if expected_len is None:
                    expected_len = len(amps)
                elif len(amps) != expected_len:
                    print(f"Pominięto {file.name}: długość sygnału {len(amps)} != {expected_len}")
                    continue

                list_features.append(features)
                list_fft_amps.append(amps)
                if frequencies is None:
                    frequencies = freqs
                    
        except Exception as e:
            print(f"Coś poszło nie tak dla pliku {file.name}: {e}")

    if list_features:
        dataframe_features = pd.DataFrame(list_features)
        dataframe_features["Timestamp"] = pd.to_datetime(dataframe_features["Timestamp"])
        waterfall_matrix = np.array(list_fft_amps).T 
        return dataframe_features, waterfall_matrix, frequencies
    else: 
        return None, None, None

def get_nasa_data(no_test: int = 2,bearing: str = "B1",filepath: Path = PATHDIR_TEST2,use_fft: bool = False,):
    """Pobiera, dzieli i przygotowuje dane dla NASA Bearing.

    use_fft=False -> zwraca cechy tabelaryczne (StandardScaler)
    use_fft=True  -> zwraca widmo FFT obcięte do 1024 prążków (dla 1D-CNN)
    """
    if no_test not in (1, 2, 3):
        raise ValueError("no_test musi być liczbą 1, 2 lub 3")
    if bearing not in ["B1", "B2", "B3", "B4"]:
        raise ValueError("bearing musi być jednym z: B1, B2, B3, B4")

    # Wczytanie tabeli i macierzy FFT
    dataframe, waterfall_matrix, freqs = create_full_dataset_for_bearing(filepath, no_test, bearing)
    df_sorted = dataframe.sort_values(by="Timestamp").reset_index(drop=True)

    # Indeksy podziału chronologicznego
    idx_train = 350
    idx_val = 600

    y_val = (df_sorted.iloc[idx_train:idx_val].index >= 530).astype(int)
    y_test = (df_sorted.iloc[idx_val:].index >= 530).astype(int)

    if use_fft:
        # Macierz FFT: ułożenie [liczba_plików, liczba_częstotliwości]
        # Jeśli waterfall_matrix ma kształt [freqs, pliki], transponujemy .T
        if waterfall_matrix.shape[0] > waterfall_matrix.shape[1]:
            fft_data = waterfall_matrix.T
        else:
            fft_data = waterfall_matrix

        # Obcinamy do pierwszych 1024 prążków widma (tam jest kluczowa fizyka drgań)
        fft_subset = fft_data[:, :1024].astype(np.float32)

        # Normalizacja widma do zakresu [0, 1] na podstawie stanu zdrowego (train)
        max_val = np.max(fft_subset[:idx_train]) + 1e-6
        fft_norm = fft_subset / max_val

        X_train = fft_norm[0:idx_train]
        X_val = fft_norm[idx_train:idx_val]
        X_test = fft_norm[idx_val:]

    else:
        features = [
            f"{bearing}_RMS",
            f"{bearing}_Kurtosis",
            f"{bearing}_Skewness",
            f"{bearing}_Freq_Centroid",
        ]
        pipe = get_pipeline()
        X_train = pipe.fit_transform(df_sorted.iloc[0:idx_train][features])
        X_val = pipe.transform(df_sorted.iloc[idx_train:idx_val][features])
        X_test = pipe.transform(df_sorted.iloc[idx_val:][features])

    return X_train, X_val, X_test, y_val, y_test

from scipy.signal import spectrogram


def get_nasa_stft_data(
    no_test: int = 2,
    bearing: str = "B1",
    filepath: Path = PATHDIR_TEST2,
    nperseg: int = 256,
    noverlap: int = 128,
):
    """Generuje obrazy spektrogramów STFT 2D dla NASA Bearing.

    Zwraca: X_train, X_val, X_test, y_val, y_test
    Kształt X: [Liczba_Próbek, Wysokość_STFT, Szerokość_STFT]
    """
    files = sorted([f for f in filepath.iterdir() if not f.name.startswith(".")])

    stft_list = []
    timestamps = []

    col_idx = 0  # B1 w test 2 to kolumna 0
    if no_test == 1:
        # W teście 1 mamy B1_X, B1_Y itd.
        mapping = {
            "B1": 0,
            "B2": 2,
            "B3": 4,
            "B4": 6,
        }  # bierzemy oś X jako główną
        col_idx = mapping.get(bearing, 0)

    print(f"Generowanie spektrogramów STFT dla NASA (Test {no_test}, {bearing})...")

    for f in files:
        try:
            # Wczytujemy surowy sygnał
            raw = pd.read_csv(f, sep="\t", header=None, usecols=[col_idx])
            sig = raw[col_idx].to_numpy(dtype=np.float32)
            sig = detrend(sig, type="linear")

            # Liczymy spektrogram STFT
            freqs, times, Sxx = spectrogram(
                sig, fs=Fs, window="hann", nperseg=nperseg, noverlap=noverlap
            )

            # Obcinamy do 5000 Hz (tam siedzi fizyka łożyska)
            mask = freqs <= 5000
            Sxx_sub = Sxx[mask, :]

            # Decybele (dB)
            Sxx_db = 10.0 * np.log10(Sxx_sub + 1e-6)

            stft_list.append(Sxx_db)
            timestamps.append(
                datetime.datetime.strptime(f.name, "%Y.%m.%d.%H.%M.%S")
            )
        except Exception as e:
            continue

    # Tablica 3D: [N_plików, H_freq, W_time]
    X_all = np.array(stft_list, dtype=np.float32)

    # Sortowanie chronologiczne
    sort_idx = np.argsort(timestamps)
    X_all = X_all[sort_idx]

    # Podział chronologiczny NASA
    idx_train = 350
    idx_val = 600

    y_val = (np.arange(idx_train, idx_val) >= 530).astype(int)
    y_test = (np.arange(idx_val, len(X_all)) >= 530).astype(int)

    # Normalizacja Min-Max na podstawie stanu zdrowego (train)
    min_val = np.min(X_all[:idx_train])
    max_val = np.max(X_all[:idx_train]) + 1e-6
    X_all_norm = (X_all - min_val) / (max_val - min_val)

    X_train = X_all_norm[:idx_train]
    X_val = X_all_norm[idx_train:idx_val]
    X_test = X_all_norm[idx_val:]

    print(f"NASA STFT Ready! Kształt pojedynczego obrazka: {X_train.shape[1:]}")
    return X_train, X_val, X_test, y_val, y_test