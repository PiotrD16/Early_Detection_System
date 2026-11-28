from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.fft import rfft, rfftfreq
from scipy.io import loadmat
from scipy.signal import detrend, get_window, hilbert, spectrogram

from preprocessing.pipeline import get_pipeline
from train_test_split.crc32_splitter import split_train_test_by_id

Fs = 64_000

# Path to the dataset:
BASE_DIR = Path(__file__).resolve().parent
PADERBORN_ROOT = BASE_DIR.parent.parent / "datasets" / "Paderborn"


def extract_vibration_from_mat(filepath: Path) -> np.ndarray:
    """Extracts the vibration_1 channel from the Paderborn MATLAB structure."""
    filepath = Path(filepath)
    file = loadmat(str(filepath))
    main_key = filepath.stem

    if main_key not in file:
        raise ValueError(
            f"Couldn't find MATLAB variable {main_key!r} in {filepath}"
        )

    data_struct = file[main_key][0, 0]
    channels = np.asarray(data_struct["Y"]).reshape(-1)
    for channel in channels:
        channel_name = str(np.asarray(channel["Name"]).squeeze()).strip().lower()
        if channel_name == "vibration_1":
            vibration_signal = np.asarray(channel["Data"]).reshape(-1)
            if not np.issubdtype(vibration_signal.dtype, np.number):
                raise ValueError(
                    f"Channel 'vibration_1' in {filepath} is not numeric"
                )
            if vibration_signal.size == 0:
                raise ValueError(
                    f"Channel 'vibration_1' in {filepath} is empty"
                )
            return vibration_signal

    raise ValueError(f"Channel 'vibration_1' not found in {filepath}")


def load_data_from_file(filepath: Path):
    filepath = Path(filepath)

    try:
        signal = extract_vibration_from_mat(filepath)
        parts = filepath.stem.split("_")

        bearing_code = parts[3] if len(parts) > 3 else "Unknown"

        if bearing_code.startswith("K0"):
            fault_type = "Healthy"
        elif bearing_code.startswith("KA"):
            fault_type = "Outer_Race"
        elif bearing_code.startswith("KI"):
            fault_type = "Inner_Race"
        elif bearing_code.startswith("KB"):
            fault_type = "Combined"
        else:
            fault_type = "Other"

        # Konwersja kodów warunków pracy na czyste wartości liczbowe:
        rpm_str = parts[0] if len(parts) > 0 else ""
        torque_str = parts[1] if len(parts) > 1 else ""
        force_str = parts[2] if len(parts) > 2 else ""

        rpm_val = 1500.0 if rpm_str == "N15" else 900.0
        torque_val = 0.7 if torque_str == "M07" else 0.1
        force_val = 1000.0 if force_str == "F10" else 400.0

        features = {
            "Filename": filepath.name,
            "Rotation_Speed": rpm_str,
            "Torque": torque_str,
            "Force": force_str,
            "RPM": rpm_val,
            "Torque_Nm": torque_val,
            "Force_N": force_val,
            "Bearing_Code": bearing_code,  # np. K001, KA04
            "Fault_Type": fault_type,  # Healthy / Outer_Race / Inner_Race
            "Is_Normal": 1 if fault_type == "Healthy" else 0,
        }

        signal = signal.astype(np.float32, copy=False)
        target_samples = 131_072
        if len(signal) < target_samples:
            return None, None, None
        signal = signal[:target_samples]

        # Detrend liniowy
        signal = detrend(signal, type="linear")

        # Okno Hanna
        window = get_window("hann", len(signal))

        # Cechy czasowe
        RMS = np.sqrt(np.mean(signal**2))
        max_amp = np.max(np.abs(signal))
        mean_abs_value = np.mean(np.abs(signal))
        shape_factor = RMS / (mean_abs_value + 1e-6)
        mianownik_do_margin_factor = np.mean(np.sqrt(np.abs(signal))) ** 2

        features["Kurtosis"] = stats.kurtosis(signal, fisher=True)
        features["Skewness"] = stats.skew(signal)
        features["RMS"] = RMS
        features["Max_Amp"] = max_amp
        features["Crest_Factor"] = max_amp / (RMS + 1e-6)
        features["Shape_Factor"] = shape_factor
        features["Margin_Factor"] = max_amp / (
            mianownik_do_margin_factor + 1e-6
        )

        # FFT
        fft_amps = np.abs(rfft(window * signal))
        fft_amps *= 2 / window.sum()
        fft_freqs = rfftfreq(len(signal), d=1 / Fs)

        # Cechy widmowe
        features["Freq_Centroid"] = np.sum(fft_freqs * fft_amps) / (
            np.sum(fft_amps) + 1e-6
        )
        features["Freq_RMS"] = np.sqrt(
            np.sum((fft_freqs**2) * fft_amps) / (np.sum(fft_amps) + 1e-6)
        )

        # Pasmo wysokoczęstotliwościowe (High-Frequency Band)
        hf_band = (fft_freqs >= 4000) & (fft_freqs <= 20_000)
        total_energy = np.sum(fft_amps**2)
        features["HF_Energy"] = np.sum(fft_amps[hf_band] ** 2) / (
            total_energy + 1e-6
        )

        # Obwiednia sygnału (Hilbert)
        hilbert_signal = np.abs(hilbert(signal))
        hilbert_ac = hilbert_signal - np.mean(hilbert_signal)

        features["Hilbert_Kurtosis"] = stats.kurtosis(
            hilbert_ac, fisher=True
        ).astype(float)
        features["Hilbert_RMS"] = np.sqrt(np.mean(hilbert_ac**2))

        return features, fft_amps, fft_freqs

    except (ValueError, OSError, KeyError) as e:
        print(f"Błąd w pliku {filepath.name}: {e}")
        return None, None, None


def create_full_dataset_for_bearing(filepath: Path, mode: str = "all"):
    """Tworzy zestaw danych z Paderborn.

    Parametr mode:
        - 'healthy': tylko zdrowe foldery (K001-K006)
        - 'damaged': tylko uszkodzone (KA, KI, KB)
        - 'all': wszystkie dostępne foldery
    """
    if not isinstance(filepath, Path):
        raise TypeError(
            "Parametr 'filepath' musi być obiektem typu pathlib.Path"
        )
    if not filepath.exists():
        raise FileNotFoundError(f"Plik pod ścieżką '{filepath}' nie istnieje.")

    all_folders = [
        folder
        for folder in sorted(filepath.iterdir())
        if folder.is_dir() and folder.name.startswith("K")
    ]

    if mode == "healthy":
        selected_folders = [
            f for f in all_folders if not f.name.startswith(("KA", "KI", "KB"))
        ]
    elif mode == "damaged":
        selected_folders = [
            f for f in all_folders if f.name.startswith(("KA", "KI", "KB"))
        ]
    elif mode == "all":
        selected_folders = all_folders
    else:
        raise ValueError(
            "Parametr mode musi mieć wartość: 'healthy', 'damaged' lub 'all'"
        )

    list_features = []
    list_fft_amps = []
    frequencies = None

    for folder in selected_folders:
        print(f"Przetwarzanie folderu: {folder.name}...")
        mat_files = sorted(f for f in folder.iterdir() if f.suffix == ".mat")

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
        lengths = {len(a) for a in list_fft_amps}
        if len(lengths) != 1:
            raise ValueError(f"Niespójne długości FFT: {sorted(lengths)}")

        dataframe_features = pd.DataFrame(list_features)
        fft_feature_matrix = np.array(list_fft_amps)
        return dataframe_features, fft_feature_matrix, frequencies

    return None, None, None


def get_paderborn_data(
    filepath: Path = PADERBORN_ROOT,
    use_fft: bool = False,
    include_operating_conditions: bool = False,
):
    """Pobiera, dzieli i przygotowuje dane dla Paderborn University.

    use_fft=False -> zwraca wyselekcjonowane cechy tabelaryczne (StandardScaler)
    use_fft=True  -> zwraca widmo FFT obcięte do 1024 prążków (dla 1D-CNN)
    include_operating_conditions=True -> dodaje kolumny RPM, Torque_Nm, Force_N
    """
    if filepath is None or not filepath.exists():
        raise ValueError(f"Nie można odnaleźć pliku pod ścieżką: {filepath}")

    df_healthy, fft_healthy, _ = create_full_dataset_for_bearing(
        filepath, mode="healthy"
    )
    df_damaged, fft_damaged, _ = create_full_dataset_for_bearing(
        filepath, mode="damaged"
    )

    train_bearings = ["K001", "K002", "K004", "K005"]
    val_bearings = ["K003"]
    test_bearings = ["K006"]

    mask_train = df_healthy["Bearing_Code"].isin(train_bearings)
    mask_val = df_healthy["Bearing_Code"].isin(val_bearings)
    mask_test = df_healthy["Bearing_Code"].isin(test_bearings)

    healthy_train = df_healthy[mask_train]
    healthy_val = df_healthy[mask_val]
    healthy_test = df_healthy[mask_test]

    damaged_val, damaged_test = split_train_test_by_id(
        df_damaged, test_ratio=0.70, column="Bearing_Code"
    )

    df_train = healthy_train.reset_index(drop=True)
    df_val = (
        pd.concat([healthy_val, damaged_val], ignore_index=True)
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )
    df_test = (
        pd.concat([healthy_test, damaged_test], ignore_index=True)
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )

    y_val = (df_val["Is_Normal"] == 0).astype(int)
    y_test = (df_test["Is_Normal"] == 0).astype(int)

    if use_fft:
        fft_h_sub = fft_healthy[:, :1024].astype(np.float32)
        fft_d_sub = fft_damaged[:, :1024].astype(np.float32)

        max_val = np.max(fft_h_sub[healthy_train.index]) + 1e-6
        fft_h_sub /= max_val
        fft_d_sub /= max_val

        X_train = fft_h_sub[healthy_train.index]

        val_h = fft_h_sub[healthy_val.index]
        val_d = fft_d_sub[damaged_val.index]
        X_val = np.vstack([val_h, val_d])

        test_h = fft_h_sub[healthy_test.index]
        test_d = fft_d_sub[damaged_test.index]
        X_test = np.vstack([test_h, test_d])

    else:
        features = [
            "RMS",
            "Kurtosis",
            "Skewness",
            "Freq_Centroid",
            "HF_Energy",
            "Hilbert_Kurtosis",
        ]
        if include_operating_conditions:
            features = ["RPM", "Torque_Nm", "Force_N"] + features

        pipeline = get_pipeline()
        X_train = pipeline.fit_transform(df_train[features])
        X_val = pipeline.transform(df_val[features])
        X_test = pipeline.transform(df_test[features])

    return X_train, X_val, X_test, y_val, y_test


def get_paderborn_stft_data(
    filepath: Path = PADERBORN_ROOT, nperseg: int = 256, noverlap: int = 128
):
    """Generuje obrazy spektrogramów STFT 2D dla Paderborn (Cross-Bearing) z użyciem splittera crc32.

    Zwraca: X_train, X_val, X_test, y_val, y_test
    """
    if filepath is None or not filepath.exists():
        raise ValueError(f"Błędna ścieżka: {filepath}")

    def process_paderborn_folders(mode_prefix):
        folders = [
            f
            for f in sorted(filepath.iterdir())
            if f.is_dir() and f.name.startswith(mode_prefix)
        ]
        stft_imgs = []
        bearing_codes = []

        for folder in folders:
            mat_files = sorted(f for f in folder.iterdir() if f.suffix == ".mat")
            for f in mat_files:
                try:
                    sig = extract_vibration_from_mat(f)
                    if len(sig) < 131_072:
                        continue
                    sig = detrend(
                        sig[:131_072].astype(np.float32), type="linear"
                    )

                    freqs, times, Sxx = spectrogram(
                        sig,
                        fs=Fs,
                        window="hann",
                        nperseg=nperseg,
                        noverlap=noverlap,
                    )
                    mask = freqs <= 5000
                    Sxx_db = 10.0 * np.log10(Sxx[mask, :] + 1e-6)

                    stft_imgs.append(Sxx_db)
                    bearing_codes.append(f.stem.split("_")[3])
                except Exception:
                    continue

        return np.array(stft_imgs, dtype=np.float32), pd.DataFrame(
            {"Bearing_Code": bearing_codes}
        )

    print("Generowanie spektrogramów STFT dla Paderborn...")
    X_healthy, df_h = process_paderborn_folders(mode_prefix=("K0"))
    X_damaged, df_d = process_paderborn_folders(mode_prefix=("KA", "KI", "KB"))

    train_bearings = ["K001", "K002", "K004", "K005"]
    val_bearings = ["K003"]
    test_bearings = ["K006"]

    idx_tr = np.where(df_h["Bearing_Code"].isin(train_bearings))[0]
    idx_v = np.where(df_h["Bearing_Code"].isin(val_bearings))[0]
    idx_te = np.where(df_h["Bearing_Code"].isin(test_bearings))[0]

    df_d_val, df_d_test = split_train_test_by_id(
        df_d, test_ratio=0.70, column="Bearing_Code"
    )
    idx_d_val = df_d_val.index.to_numpy()
    idx_d_test = df_d_test.index.to_numpy()

    X_train = X_healthy[idx_tr]
    X_val = np.vstack([X_healthy[idx_v], X_damaged[idx_d_val]])
    X_test = np.vstack([X_healthy[idx_te], X_damaged[idx_d_test]])

    y_val = np.array([0] * len(idx_v) + [1] * len(idx_d_val))
    y_test = np.array([0] * len(idx_te) + [1] * len(idx_d_test))

    min_v = np.min(X_train)
    max_v = np.max(X_train) + 1e-6
    X_train = (X_train - min_v) / (max_v - min_v)
    X_val = (X_val - min_v) / (max_v - min_v)
    X_test = (X_test - min_v) / (max_v - min_v)

    print(
        f"Paderborn STFT Ready! Kształt pojedynczego obrazka: {X_train.shape[1:]}"
    )
    return X_train, X_val, X_test, y_val, y_test