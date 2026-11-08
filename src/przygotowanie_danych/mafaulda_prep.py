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

def get_mafaulda_data(filepath: Path = NORMAL_DIR, column_name: str = "Underhang_Axial", filepath_anomaly: Path = UNDERHANG_DIR):
    if not filepath.exists() or not isinstance(filepath, Path):
        raise ValueError("Ścieżka nie istnieje lub podano niepoprawny typ (oczekiwano Path)")
    if column_name is None or column_name not in COLUMN_NAMES:
        raise ValueError("Podano niepoprawną nazwę kolumny")

    df_healthy, _, _ = create_full_dataset_for_bearing(filepath, column_name)
    df_anomaly, _, _ = create_full_dataset_for_bearing(filepath_anomaly, column_name)

    features = [
        "Rotation_Frequency",
        f"{column_name}_RMS",
        f"{column_name}_Kurtosis",
        f"{column_name}_Skewness",
        f"{column_name}_Freq_Centroid",
    ]

    df_healthy_shuffled = df_healthy.sample(frac=1, random_state=42).reset_index(drop=True)

    n_healthy = len(df_healthy_shuffled)
    n_train = int(n_healthy * 0.7)
    n_val = int(n_healthy * 0.15)

    df_train = df_healthy_shuffled[:n_train]
    df_val = df_healthy_shuffled[n_train:n_train+n_val]
    df_test = df_healthy_shuffled[n_train+n_val:]

    anomaly_val, anomaly_test = split_train_test_by_id(df_anomaly,0.7 , column="Path_ID")

    df_val = pd.concat([df_val, anomaly_val], ignore_index=True).reset_index(drop=True)
    df_test = pd.concat([df_test, anomaly_test], ignore_index=True).reset_index(drop=True)

    pipeline = get_pipeline()
    X_train = pipeline.fit_transform(df_train[features])
    X_val = pipeline.transform(df_val[features])
    X_test = pipeline.transform(df_test[features])

    y_val = (df_val["Is_Normal"] == 0).astype(int).to_numpy()
    y_test = (df_test["Is_Normal"] == 0).astype(int).to_numpy()

    return X_train, X_val, X_test, y_val, y_test