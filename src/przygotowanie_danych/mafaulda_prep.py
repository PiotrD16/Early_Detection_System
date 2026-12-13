from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from scipy.signal import detrend, get_window, spectrogram
from scipy import stats
from sklearn.preprocessing import StandardScaler

from train_test_split.crc32_splitter import split_train_test_by_id

BASE_DIR = Path(__file__).resolve().parent
MAFAULDA_ROOT = BASE_DIR.parent.parent / "datasets" / "MaFaulDa" / "mafaulda"
NORMAL_DIR = MAFAULDA_ROOT / "normal"
IMBALANCE_DIR = MAFAULDA_ROOT / "imbalance"
MISALIGNMENT_H_DIR = MAFAULDA_ROOT / "horizontal-misalignment"
UNDERHANG_DIR = MAFAULDA_ROOT / "underhang"
OVERHANG_DIR = MAFAULDA_ROOT / "overhang"

Fs = 50_000
SAMPLE_COUNT = 131_072
AXIS_NAMES = [
    "Underhang_Axial",
    "Underhang_Radial",
    "Underhang_Tangential",
]
COLUMN_NAMES = [
    "Tachometer",
    *AXIS_NAMES,
    "Overhang_Axial",
    "Overhang_Radial",
    "Overhang_Tangential",
    "Microphone",
]


def load_data_from_file(filepath: Path, target_col: str):
    """Load one MAFAULDA file and compute the legacy per-axis EDA features."""
    filepath = Path(filepath)
    if target_col not in COLUMN_NAMES:
        raise ValueError(f"Nieznana kolumna '{target_col}'. Dostępne: {COLUMN_NAMES}")

    try:
        column_index = COLUMN_NAMES.index(target_col)
        raw = pd.read_csv(
            filepath,
            sep=",",
            header=None,
            usecols=[column_index],
            nrows=SAMPLE_COUNT,
        )
        if len(raw) < SAMPLE_COUNT:
            return None, None, None

        signal = detrend(raw.iloc[:, 0].to_numpy(dtype=np.float32), type="linear")
        window = get_window("hann", len(signal))
        rms = np.sqrt(np.mean(signal**2))
        max_amp = np.max(np.abs(signal))
        mean_abs_value = np.mean(np.abs(signal))
        fft_amplitudes = np.abs(rfft(window * signal))
        fft_amplitudes *= 2 / window.sum()
        frequencies = rfftfreq(len(signal), d=1 / Fs)
        try:
            relative_path = filepath.relative_to(MAFAULDA_ROOT)
        except ValueError:
            relative_path = Path(filepath.name)

        try:
            rotation_frequency = float(filepath.stem)
        except ValueError:
            rotation_frequency = np.nan

        features = {
            "Path_ID": str(relative_path),
            "Rotation_Frequency": rotation_frequency,
            "Is_Normal": int("normal" in {part.lower() for part in filepath.parts}),
            f"{target_col}_RMS": rms,
            f"{target_col}_Kurtosis": stats.kurtosis(signal, fisher=True),
            f"{target_col}_Skewness": stats.skew(signal),
            f"{target_col}_Max_Amp": max_amp,
            f"{target_col}_Crest_Factor": max_amp / (rms + 1e-6),
            f"{target_col}_Shape_Factor": rms / (mean_abs_value + 1e-6),
            f"{target_col}_Margin_Factor": max_amp
            / (np.mean(np.sqrt(np.abs(signal))) ** 2 + 1e-6),
            f"{target_col}_Freq_Centroid": np.sum(frequencies * fft_amplitudes)
            / (np.sum(fft_amplitudes) + 1e-6),
            f"{target_col}_Freq_RMS": np.sqrt(
                np.sum(frequencies**2 * fft_amplitudes)
                / (np.sum(fft_amplitudes) + 1e-6)
            ),
        }
        return features, fft_amplitudes, frequencies
    except (pd.errors.ParserError, pd.errors.EmptyDataError, OSError, ValueError) as error:
        print(f"Błąd w pliku {filepath.name}: {error}")
        return None, None, None


def create_full_dataset_for_bearing(filepath: Path, target_col: str):
    """Build the legacy feature table and FFT matrix used by MAFAULDA EDA."""
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Ścieżka '{filepath}' nie istnieje.")
    if target_col not in COLUMN_NAMES:
        raise ValueError(f"Nieznana kolumna '{target_col}'. Dostępne: {COLUMN_NAMES}")

    feature_rows = []
    fft_rows = []
    frequencies = None
    csv_files = sorted(
        file
        for file in filepath.rglob("*.csv")
        if file.is_file()
        and not any(part.startswith(".") for part in file.relative_to(filepath).parts)
    )
    for file in csv_files:
        features, amplitudes, file_frequencies = load_data_from_file(file, target_col)
        if features is not None:
            feature_rows.append(features)
            fft_rows.append(amplitudes)
            if frequencies is None:
                frequencies = file_frequencies

    if not feature_rows:
        return None, None, None
    return pd.DataFrame(feature_rows), np.asarray(fft_rows), frequencies


def _read_dataset(include_stft: bool = False, nperseg: int = 256, noverlap: int = 128):
    if not MAFAULDA_ROOT.exists():
        raise FileNotFoundError(f"Nie znaleziono zbioru MAFAULDA: {MAFAULDA_ROOT}")

    feature_rows = []
    fft_rows = []
    stft_rows = []
    for filepath in sorted(MAFAULDA_ROOT.rglob("*.csv")):
        relative_path = filepath.relative_to(MAFAULDA_ROOT)
        if any(part.startswith(".") for part in relative_path.parts):
            continue

        try:
            raw = pd.read_csv(
                filepath,
                sep=",",
                header=None,
                usecols=[1, 2, 3],
                nrows=SAMPLE_COUNT,
            )
        except (pd.errors.ParserError, pd.errors.EmptyDataError, OSError, ValueError) as error:
            print(f"Błąd w pliku {filepath.name}: {error}")
            continue

        if len(raw) < SAMPLE_COUNT:
            continue

        signals = raw.to_numpy(dtype=np.float32, copy=False).T
        if not np.isfinite(signals).all():
            print(f"Pominięto plik {filepath.name}: sygnał zawiera niefinitywne wartości.")
            continue

        is_normal = int("normal" in {part.lower() for part in relative_path.parts})
        try:
            rotation_frequency = float(filepath.stem)
        except ValueError:
            rotation_frequency = np.nan

        row = {
            "Path_ID": str(relative_path),
            "Rotation_Frequency": rotation_frequency,
            "Is_Normal": is_normal,
        }
        file_fft = []
        file_stft = []
        for axis_name, signal in zip(AXIS_NAMES, signals):
            signal = detrend(signal.astype(np.float64), type="linear")
            rms = np.sqrt(np.mean(signal**2))
            max_amp = np.max(np.abs(signal))
            mean_abs = np.mean(np.abs(signal))
            window = get_window("hann", len(signal))
            fft_amplitudes = np.abs(rfft(window * signal)) * (2.0 / window.sum())
            frequencies = rfftfreq(len(signal), d=1 / Fs)
            spectral_energy = np.sum(fft_amplitudes**2) + 1e-6

            row[f"{axis_name}_RMS"] = rms
            row[f"{axis_name}_Kurtosis"] = stats.kurtosis(signal, fisher=True)
            row[f"{axis_name}_Skewness"] = stats.skew(signal)
            row[f"{axis_name}_Max_Amp"] = max_amp
            row[f"{axis_name}_Crest_Factor"] = max_amp / (rms + 1e-6)
            row[f"{axis_name}_Shape_Factor"] = rms / (mean_abs + 1e-6)
            row[f"{axis_name}_Margin_Factor"] = max_amp / (
                np.mean(np.sqrt(np.abs(signal))) ** 2 + 1e-6
            )
            row[f"{axis_name}_Freq_Centroid"] = (
                np.sum(frequencies * fft_amplitudes)
                / (np.sum(fft_amplitudes) + 1e-6)
            )
            row[f"{axis_name}_Freq_RMS"] = np.sqrt(
                np.sum(frequencies**2 * fft_amplitudes)
                / (np.sum(fft_amplitudes) + 1e-6)
            )
            row[f"{axis_name}_HF_Energy"] = np.sum(
                fft_amplitudes[(frequencies >= 4000) & (frequencies <= 20_000)] ** 2
            ) / spectral_energy
            file_fft.append(np.log1p(fft_amplitudes[:1024]).astype(np.float32))

            if include_stft:
                freqs, _, power_spectrum = spectrogram(
                    signal,
                    fs=Fs,
                    window="hann",
                    nperseg=nperseg,
                    noverlap=noverlap,
                )
                file_stft.append(
                    np.log10(power_spectrum[freqs <= 5000] + 1e-12).astype(
                        np.float32
                    )
                )

        feature_rows.append(row)
        fft_rows.append(file_fft)
        if include_stft:
            stft_rows.append(file_stft)

    if not feature_rows:
        raise ValueError(f"Nie znaleziono poprawnych plików CSV w: {MAFAULDA_ROOT}")

    dataframe = pd.DataFrame(feature_rows)
    fft_data = np.asarray(fft_rows, dtype=np.float32)
    stft_data = np.asarray(stft_rows, dtype=np.float32) if include_stft else None
    return dataframe, fft_data, stft_data


def _split_indices(dataframe: pd.DataFrame):
    healthy = dataframe[dataframe["Is_Normal"] == 1].sample(
        frac=1, random_state=42
    )
    n_train = int(len(healthy) * 0.70)
    n_val = int(len(healthy) * 0.15)
    train = healthy.iloc[:n_train]
    healthy_val = healthy.iloc[n_train : n_train + n_val]
    healthy_test = healthy.iloc[n_train + n_val :]

    anomalies = dataframe[dataframe["Is_Normal"] == 0]
    anomaly_val, anomaly_test = split_train_test_by_id(
        anomalies, test_ratio=0.70, column="Path_ID"
    )

    val = pd.concat([healthy_val, anomaly_val]).sample(frac=1, random_state=42)
    test = pd.concat([healthy_test, anomaly_test]).sample(frac=1, random_state=42)
    return train, val, test


def _labels(dataframe: pd.DataFrame):
    return (dataframe["Is_Normal"] == 0).astype(np.int64).to_numpy()


def get_mafaulda_data(use_fft: bool = False):
    """Prepare 13 scaled features or three-axis FFT spectra for MAFAULDA."""
    dataframe, fft_data, _ = _read_dataset()
    train, val, test = _split_indices(dataframe)

    if use_fft:
        scaler = StandardScaler()
        train_flat = fft_data[train.index].reshape(len(train), -1)
        val_flat = fft_data[val.index].reshape(len(val), -1)
        test_flat = fft_data[test.index].reshape(len(test), -1)
        X_train = scaler.fit_transform(train_flat).reshape(-1, 3, 1024)
        X_val = scaler.transform(val_flat).reshape(-1, 3, 1024)
        X_test = scaler.transform(test_flat).reshape(-1, 3, 1024)
    else:
        features = ["Rotation_Frequency"] + [
            f"{axis}_{feature}"
            for axis in AXIS_NAMES
            for feature in ("RMS", "Kurtosis", "Skewness", "Freq_Centroid")
        ]
        scaler = StandardScaler()
        X_train = scaler.fit_transform(dataframe.loc[train.index, features])
        X_val = scaler.transform(dataframe.loc[val.index, features])
        X_test = scaler.transform(dataframe.loc[test.index, features])

    return (
        np.asarray(X_train, dtype=np.float32),
        np.asarray(X_val, dtype=np.float32),
        np.asarray(X_test, dtype=np.float32),
        _labels(val),
        _labels(test),
    )


def get_mafaulda_stft_data(nperseg: int = 256, noverlap: int = 128):
    """Prepare three-axis log-PSD spectrograms, normalized using training data."""
    dataframe, _, stft_data = _read_dataset(
        include_stft=True, nperseg=nperseg, noverlap=noverlap
    )
    train, val, test = _split_indices(dataframe)

    X_train = stft_data[train.index]
    X_val = stft_data[val.index]
    X_test = stft_data[test.index]
    min_value = float(np.min(X_train))
    max_value = float(np.max(X_train))
    value_range = max(max_value - min_value, 1e-6)

    X_train = (X_train - min_value) / value_range
    X_val = (X_val - min_value) / value_range
    X_test = (X_test - min_value) / value_range

    return (
        np.asarray(X_train, dtype=np.float32),
        np.asarray(X_val, dtype=np.float32),
        np.asarray(X_test, dtype=np.float32),
        _labels(val),
        _labels(test),
    )
