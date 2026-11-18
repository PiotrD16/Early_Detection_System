import numpy as np
import pandas as pd
from pathlib import Path
from scipy.fft import rfft, rfftfreq
from scipy.signal import get_window, detrend
from scipy import stats

from preprocessing.pipeline import get_pipeline
from train_test_split.crc32_splitter import split_train_test_by_id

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

# Kolumny danych wibracyjnych (indeksy 1-6; kol. 0 = tachometr, kol. 7 = mikrofon)
COLUMN_NAMES = [
    'Tachometer', 'Underhang_Axial', 'Underhang_Radial', 'Underhang_Tangential',
    'Overhang_Axial', 'Overhang_Radial', 'Overhang_Tangential', 'Microphone'
]

def load_data_from_file(filepath: Path, target_col: str):
    """
    Ładuje pojedynczy plik MaFaulDa i wylicza cechy oraz FFT dla WYBRANEJ kolumny/kanału (target_col).

    Pipeline identyczny jak dla NASA:
      - float64 + detrend liniowy,
      - okno Hanna przed FFT,
      - widmo amplitudowe jednostronne (2 / sum(window)),
      - cechy czasowe: RMS, Kurtosis (excess), Skewness, Max_Amp, Crest_Factor, Shape_Factor,
      - cechy widmowe: Freq_Centroid, Freq_RMS.

    Zwraca:
        pd.DataFrame (1 wiersz z cechami), np.array (amplitudy FFT), np.array (częstotliwości)
    """
    filepath = Path(filepath)

    if target_col not in COLUMN_NAMES:
        raise ValueError(
            f"Kolumna '{target_col}' nie występuje w MaFaulDa. Wybierz z: {COLUMN_NAMES}"
        )

    try:
        dataframe_raw = pd.read_csv(
            filepath, sep=',', header=None,
            usecols=[target_col], names=COLUMN_NAMES
        )   

        is_normal = 1 if "normal" in filepath.parts else 0

        # Wydobycie czestotliwosci obrotu z nazwy pliku:
        try:
            rotation_freq = float(filepath.stem)
            rel_path = str(filepath.relative_to(MAFAULDA_ROOT))
        except ValueError:
            rotation_freq = np.nan
            rel_path = filepath.name

        features = {
            "Path_ID": rel_path,
            "Rotation_Frequency": rotation_freq,
            "Is_Normal": is_normal
            }

        signal = dataframe_raw[target_col].to_numpy(dtype=np.float32)

        target_samples = 131_072
        if len(signal) < target_samples:
            return None, None, None 
        signal = signal[:target_samples]

        # Usunięcie DC i trendu liniowego
        signal = detrend(signal, type='linear')

        # Okno Hanna przed FFT
        window = get_window('hann', len(signal))

        # Cechy czasowe:
        RMS = np.sqrt(np.mean(signal ** 2))
        max_amp = np.max(np.abs(signal))
        mean_abs_value = np.mean(np.abs(signal))
        shape_factor = RMS / (mean_abs_value + 1e-6)
        mianownik_do_margin_factor = np.mean(np.sqrt(np.abs(signal))) ** 2

        features[f"{target_col}_RMS"] = RMS
        features[f"{target_col}_Kurtosis"] = stats.kurtosis(signal, fisher=True)
        features[f"{target_col}_Skewness"] = stats.skew(signal)
        features[f"{target_col}_Max_Amp"] = max_amp
        features[f"{target_col}_Crest_Factor"] = max_amp / (RMS + 1e-6)
        features[f"{target_col}_Shape_Factor"] = shape_factor
        features[f"{target_col}_Margin_Factor"] = max_amp / (mianownik_do_margin_factor + 1e-6)

        # FFT: widmo amplitudowe jednostronne
        fft_amps = np.abs(rfft(window * signal))
        fft_amps *= 2 / window.sum()   # sinus o amplitudzie A → pik = A
        fft_freqs = rfftfreq(len(signal), d=1 / Fs)

        # Wskaźniki widmowe
        features[f"{target_col}_Freq_Centroid"] = (
            np.sum(fft_freqs * fft_amps) / (np.sum(fft_amps) + 1e-6)
        )
        features[f"{target_col}_Freq_RMS"] = np.sqrt(
            np.sum((fft_freqs ** 2) * fft_amps) / (np.sum(fft_amps) + 1e-6)
        )

        return features, fft_amps, fft_freqs

    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError, OSError) as e:
        print(f"Błąd w pliku {filepath.name}: {e}")
        return None, None, None


def create_full_dataset_for_bearing(filepath: Path, target_col: str):
    """
    Tworzy kompletny zestaw danych dla konkretnego kanału na przestrzeni całego zbioru.
    Lustro funkcji NASA 'create_full_dataset_for_bearing'.

    Zwraca:
        - dataframe_features  (zbiorcza tabela cech ze wszystkich plików),
        - spectrogram_matrix  (macierz 2D amplitud FFT [liczba_częstotliwości, liczba_plików]),
        - frequencies         (wektor osi częstotliwości w Hz).
    """
    if not isinstance(filepath, Path):
        raise TypeError("Parametr 'filepath' musi być obiektem typu pathlib.Path")
    if not filepath.exists():
        raise FileNotFoundError(f"Plik pod ścieżką '{filepath}' nie istnieje.")
    if target_col not in COLUMN_NAMES:
        raise ValueError(
            f"Kolumna '{target_col}' nie występuje w MaFaulDa. Wybierz z: {COLUMN_NAMES}"
        )

    list_features = []
    list_fft_amps = []
    frequencies = None

    csv_files = sorted(
        file
        for file in filepath.rglob('*.csv')
        if file.is_file()
        and not any(part.startswith('.') for part in file.relative_to(filepath).parts)
    )

    for file in csv_files:
        try:
            features, amps, freqs = load_data_from_file(file, target_col)

            if features is not None:
                list_features.append(features)
                list_fft_amps.append(amps)
                if frequencies is None:
                    frequencies = freqs

        except Exception as e:
            print(f"Coś poszło nie tak dla pliku {file.name}: {e}")

    if list_features:
        # Spójność długości FFT
        lengths = {len(a) for a in list_fft_amps}
        if len(lengths) != 1:
            raise ValueError(f"Niespójne długości FFT: {sorted(lengths)}")

        dataframe_features = pd.DataFrame(list_features)
        fft_features_matrix = np.array(list_fft_amps)
        return dataframe_features, fft_features_matrix, frequencies

    return None, None, None

def get_mafaulda_data(filepath: Path = NORMAL_DIR,column_name: str = "Underhang_Axial",filepath_anomaly: Path = UNDERHANG_DIR,use_fft: bool = False):
    """Pobiera, dzieli i przygotowuje dane dla MAFAULDA.

    use_fft=False -> zwraca cechy tabelaryczne (StandardScaler)
    use_fft=True  -> zwraca widmo FFT obcięte do 1024 prążków (dla 1D-CNN)
    """
    df_healthy, fft_healthy, _ = create_full_dataset_for_bearing(filepath, column_name)
    df_anomaly, fft_anomaly, _ = create_full_dataset_for_bearing(filepath_anomaly, column_name)

    # 1. Podział indeksowy stanu zdrowego (49 plików)
    df_healthy_shuffled = df_healthy.sample(frac=1, random_state=42).reset_index(drop=True)
    n_healthy = len(df_healthy_shuffled)
    n_train = int(n_healthy * 0.70)
    n_val = int(n_healthy * 0.15)

    healthy_train = df_healthy_shuffled.iloc[:n_train]
    healthy_val = df_healthy_shuffled.iloc[n_train : n_train + n_val]
    healthy_test = df_healthy_shuffled.iloc[n_train + n_val :]

    # 2. Usterki dzielimy przez crc32 (30% do val, 70% do test)
    anomaly_val, anomaly_test = split_train_test_by_id(df_anomaly, test_ratio=0.70, column="Path_ID")

    df_val = pd.concat([healthy_val, anomaly_val], ignore_index=True).sample(frac=1, random_state=42)
    df_test = pd.concat([healthy_test, anomaly_test], ignore_index=True).sample(frac=1, random_state=42)
    df_train = healthy_train.reset_index(drop=True)

    y_val = (df_val["Is_Normal"] == 0).astype(int)
    y_test = (df_test["Is_Normal"] == 0).astype(int)

    if use_fft:
        # Wyciągamy widma odpowiadające wybranym indeksom
        # Pamiętamy o ucięciu do pierwszych 1024 prążków
        fft_healthy_sub = np.log1p(fft_healthy[:, :1024].astype(np.float32))
        fft_anomaly_sub = np.log1p(fft_anomaly[:, :1024].astype(np.float32))

        # Skalowanie widm na podstawie stanu zdrowego (train)
        max_val = (np.max(fft_healthy_sub[df_healthy_shuffled.index[:n_train]])+ 1e-6)
        fft_healthy_sub /= max_val
        fft_anomaly_sub /= max_val

        X_train = fft_healthy_sub[df_healthy_shuffled.index[:n_train]]

        # Składamy walidację i test
        val_healthy_fft = fft_healthy_sub[df_healthy_shuffled.index[n_train : n_train + n_val]]
        val_anom_fft = fft_anomaly_sub[anomaly_val.index]
        X_val = np.vstack([val_healthy_fft, val_anom_fft])

        test_healthy_fft = fft_healthy_sub[df_healthy_shuffled.index[n_train + n_val :]]
        test_anom_fft = fft_anomaly_sub[anomaly_test.index]
        X_test = np.vstack([test_healthy_fft, test_anom_fft])

    else:
        features = [
            "Rotation_Frequency",
            f"{column_name}_RMS",
            f"{column_name}_Kurtosis",
            f"{column_name}_Skewness",
            f"{column_name}_Freq_Centroid",
        ]
        pipeline = get_pipeline()
        X_train = pipeline.fit_transform(df_train[features])
        X_val = pipeline.transform(df_val[features])
        X_test = pipeline.transform(df_test[features])

    return X_train, X_val, X_test, y_val, y_test

from scipy.signal import spectrogram
from train_test_split.crc32_splitter import split_train_test_by_id


def get_mafaulda_stft_data(
    filepath: Path = NORMAL_DIR,
    column_name: str = "Underhang_Axial",
    filepath_anomaly: Path = UNDERHANG_DIR,
    nperseg: int = 256,
    noverlap: int = 128,
):
    """Generuje obrazy spektrogramów STFT 2D dla MAFAULDA z użyciem splittera crc32.

    Zwraca: X_train, X_val, X_test, y_val, y_test
    """
    col_idx = COLUMN_NAMES.index(column_name)

    def process_folder(folder_path):
        csv_files = sorted(
            [f for f in folder_path.rglob("*.csv") if not f.name.startswith(".")]
        )
        stft_imgs = []
        path_ids = []

        for f in csv_files:
            try:
                df_raw = pd.read_csv(f, sep=",", header=None, usecols=[col_idx])
                sig = df_raw[col_idx].to_numpy(dtype=np.float32)
                if len(sig) < 131_072:
                    continue
                sig = detrend(sig[:131_072], type="linear")

                # STFT
                freqs, times, Sxx = spectrogram(
                    sig, fs=Fs, window="hann", nperseg=nperseg, noverlap=noverlap
                )
                mask = freqs <= 5000
                Sxx_db = 10.0 * np.log10(Sxx[mask, :] + 1e-6)

                stft_imgs.append(Sxx_db)
                path_ids.append(str(f.relative_to(MAFAULDA_ROOT)))
            except Exception:
                continue

        # Zwracamy tablicę obrazów oraz DataFrame z Path_ID do hashowania
        return np.array(stft_imgs, dtype=np.float32), pd.DataFrame(
            {"Path_ID": path_ids}
        )

    print("Generowanie spektrogramów STFT dla MAFAULDA...")
    X_healthy, df_h = process_folder(filepath)
    X_anomaly, df_a = process_folder(filepath_anomaly)

    # 1. Podział stanu zdrowego (49 plików)
    n_h = len(X_healthy)
    shuffled_idx = np.random.RandomState(42).permutation(n_h)
    n_train = int(n_h * 0.70)
    n_val = int(n_h * 0.15)

    idx_tr = shuffled_idx[:n_train]
    idx_v = shuffled_idx[n_train : n_train + n_val]
    idx_te = shuffled_idx[n_train + n_val :]

    # 2. Podział usterek za pomocą TWOJEGO splittera crc32 (30% do val, 70% do test)!
    df_a_val, df_a_test = split_train_test_by_id(
        df_a, test_ratio=0.70, column="Path_ID"
    )
    idx_a_val = df_a_val.index.to_numpy()
    idx_a_test = df_a_test.index.to_numpy()

    # 3. Składanie zbiorów
    X_train = X_healthy[idx_tr]
    X_val = np.vstack([X_healthy[idx_v], X_anomaly[idx_a_val]])
    X_test = np.vstack([X_healthy[idx_te], X_anomaly[idx_a_test]])

    y_val = np.array([0] * len(idx_v) + [1] * len(idx_a_val))
    y_test = np.array([0] * len(idx_te) + [1] * len(idx_a_test))

    # 4. Normalizacja Min-Max na bazie train
    min_v = np.min(X_train)
    max_v = np.max(X_train) + 1e-6
    X_train = (X_train - min_v) / (max_v - min_v)
    X_val = (X_val - min_v) / (max_v - min_v)
    X_test = (X_test - min_v) / (max_v - min_v)

    print(
        f"MAFAULDA STFT Ready! Kształt pojedynczego obrazka: {X_train.shape[1:]}"
    )
    return X_train, X_val, X_test, y_val, y_test