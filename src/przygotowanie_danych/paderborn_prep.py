import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from scipy.io import loadmat
from pathlib import Path
from scipy.signal import get_window, detrend
from scipy import stats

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


def load_data_from_file(filepath: Path):
    """
    Przetwarza pojedynczy plik .mat Paderborn (kanał 'vibration_1' — odczyt bez zmian).

    Pipeline spójny z NASA / MaFaulDa:
      - float64 + detrend liniowy,
      - okno Hanna przed FFT,
      - widmo amplitudowe jednostronne (2 / sum(window)),
      - cechy czasowe: RMS, Kurtosis (excess), Skewness, Max_Amp, Crest_Factor, Shape_Factor,
      - cechy widmowe: Freq_Centroid, Freq_RMS.

    Zwraca:
        pd.DataFrame (1 wiersz z cechami), np.array (amplitudy FFT), np.array (częstotliwości)
    """
    filepath = Path(filepath)

    try:
        signal = extract_vibration_from_mat(filepath)
        parts = filepath.stem.split('_')

        features = {
            "Filename": filepath.name,
            "Rotation_Speed": parts[0] if len(parts) > 0 else None,
            "Torque": parts[1] if len(parts) > 1 else None,
            "Force": parts[2] if len(parts) > 2 else None,
            "Bearing_State": parts[3] if len(parts) > 3 else None,
        }

        signal = signal.astype(np.float32, copy=False)
        target_samples = 131_072
        if len(signal) < target_samples:
            return None, None, None
        signal = signal[:target_samples]

        # Usunięcie DC i trendu liniowego
        signal = detrend(signal, type='linear')

        # Okno Hanna przed FFT
        window = get_window('hann', len(signal))

        # Cechy czasowe
        RMS = np.sqrt(np.mean(signal ** 2))
        max_amp = np.max(np.abs(signal))
        mean_abs_value = np.mean(np.abs(signal))
        shape_factor = RMS / (mean_abs_value + 1e-6)
        mianownik_do_margin_factor = np.mean(np.sqrt(np.abs(signal))) ** 2

        features["Kurtosis"] = stats.kurtosis(signal, fisher=True) # Excess kurtosis (odejmuje 3)
        features["Skewness"] = stats.skew(signal)
        features["RMS"] = RMS
        features["Max_Amp"] = max_amp
        features["Crest_Factor"] = max_amp / (RMS + 1e-6)
        features["Shape_Factor"] = shape_factor
        features["Margin_Factor"] = max_amp / (mianownik_do_margin_factor + 1e-6)
        # FFT: widmo amplitudowe jednostronne
        fft_amps = np.abs(rfft(window * signal))
        fft_amps *= 2 / window.sum()   # sinus o amplitudzie A → pik = A
        fft_freqs = rfftfreq(len(signal), d=1 / Fs)

        #Wskaźniki widmowe
        features["Freq_Centroid"] = (
            np.sum(fft_freqs * fft_amps) / (np.sum(fft_amps) + 1e-6)
        )
        features["Freq_RMS"] = np.sqrt(
            np.sum((fft_freqs ** 2) * fft_amps) / (np.sum(fft_amps) + 1e-6)
        )

        return features, fft_amps, fft_freqs

    except (ValueError, OSError, KeyError) as e:
        print(f"Błąd w pliku {filepath.name}: {e}")
        return None, None, None


def create_full_dataset_for_bearing(filepath: Path):
    """
    Tworzy kompletny zestaw danych (tylko stany zdrowe: foldery 'K*', bez KA/KI/KB).
    Lustro funkcji NASA / MaFaulDa.

    Zwraca:
        - dataframe_features  (zbiorcza tabela cech ze wszystkich plików),
        - spectrogram_matrix  (macierz 2D amplitud FFT [liczba_częstotliwości, liczba_plików]),
        - frequencies         (wektor osi częstotliwości w Hz).
    """
    if not isinstance(filepath, Path):
        raise TypeError("Parametr 'filepath' musi być obiektem typu pathlib.Path")
    if not filepath.exists():
        raise FileNotFoundError(f"Plik pod ścieżką '{filepath}' nie istnieje.")

    filepath = Path(filepath)

    # Foldery 'K*' (zdrowe), z pominięciem KA/KI/KB (uszkodzone)
    healthy_folders = [
        folder for folder in sorted(filepath.iterdir())
        if folder.is_dir()
        and folder.name.startswith('K')
        and not folder.name.startswith(('KA', 'KI', 'KB'))
    ]

    list_features = []
    list_fft_amps = []
    frequencies = None

    for folder in healthy_folders:
        print(f"Processing {folder.name}...")
        mat_files = sorted(f for f in folder.iterdir() if f.suffix == '.mat')

        for file in mat_files:
            try:
                features, amps, freqs = load_data_from_file(file)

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
        fft_feature_matrix = np.array(list_fft_amps)
        return dataframe_features, fft_feature_matrix, frequencies

    return None, None, None