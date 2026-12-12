from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from preprocessing.dsp_dataset import prepare_dsp_splits
from train_test_split.crc32_splitter import split_train_test_by_id

Fs = 64_000
BASE_DIR = Path(__file__).resolve().parent
PADERBORN_ROOT = BASE_DIR.parent.parent / "datasets" / "Paderborn"
TRAIN_BEARINGS = ("K001", "K002", "K004", "K005")
VAL_BEARINGS = ("K003",)
TEST_BEARINGS = ("K006",)


def extract_vibration_from_mat(filepath: Path) -> np.ndarray:
    """Extract the vibration_1 channel from a Paderborn MATLAB file."""
    filepath = Path(filepath)
    mat_file = loadmat(str(filepath))
    main_key = filepath.stem
    if main_key not in mat_file:
        raise ValueError(f"Zmienna {main_key!r} nie istnieje w {filepath}")
    data_struct = mat_file[main_key][0, 0]
    for channel in np.asarray(data_struct["Y"]).reshape(-1):
        channel_name = str(np.asarray(channel["Name"]).squeeze()).strip().lower()
        if channel_name == "vibration_1":
            signal = np.asarray(channel["Data"]).reshape(-1)
            if not np.issubdtype(signal.dtype, np.number) or not signal.size:
                raise ValueError(f"Niepoprawny sygnał vibration_1: {filepath}")
            return signal
    raise ValueError(f"Nie znaleziono kanału vibration_1 w {filepath}")


def _read_metadata(filepath: Path):
    parts = filepath.stem.split("_")
    if len(parts) < 4:
        raise ValueError(f"Niepoprawna nazwa pliku Paderborn: {filepath.name}")
    bearing_code = parts[3]
    rpm = 1500.0 if parts[0] == "N15" else 900.0
    torque = 0.7 if parts[1] == "M07" else 0.1
    force = 1000.0 if parts[2] == "F10" else 400.0
    return bearing_code, rpm, torque, force


def _paderborn_fault_frequencies(record):
    shaft_frequency = float(record["RPM"]) / 60.0
    return {
        "BPFO": 3.0531 * shaft_frequency,
        "BPFI": 4.9469 * shaft_frequency,
    }


def _load_paderborn_representations(
    filepath: Path = PADERBORN_ROOT,
    include_operating_conditions: bool = False,
    requested=("features", "ses", "stft", "sequence"),
):
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Brak katalogu Paderborn: {filepath}")

    records_list = []
    for folder in sorted(filepath.iterdir()):
        if not folder.is_dir() or not folder.name.startswith("K"):
            continue
        is_healthy = folder.name in {
            *TRAIN_BEARINGS,
            *VAL_BEARINGS,
            *TEST_BEARINGS,
        }
        is_fault = folder.name.startswith(("KA", "KI", "KB"))
        if not is_healthy and not is_fault:
            continue
        for mat_path in sorted(folder.glob("*.mat")):
            bearing_code, rpm, torque, force = _read_metadata(mat_path)
            records_list.append(
                {
                    "Path": mat_path,
                    "Path_ID": str(mat_path.relative_to(filepath)),
                    "Filename": mat_path.name,
                    "Bearing_Code": bearing_code,
                    "RPM": rpm,
                    "Torque_Nm": torque,
                    "Force_N": force,
                    "Is_Normal": int(is_healthy),
                }
            )
    records = pd.DataFrame(records_list)
    if records.empty:
        raise ValueError(f"Nie znaleziono plików pomiarowych w: {filepath}")

    healthy = records[records["Is_Normal"] == 1]
    train_idx = healthy.index[healthy["Bearing_Code"].isin(TRAIN_BEARINGS)].to_numpy()
    val_healthy = healthy.index[healthy["Bearing_Code"].isin(VAL_BEARINGS)].to_numpy()
    test_healthy = healthy.index[healthy["Bearing_Code"].isin(TEST_BEARINGS)].to_numpy()
    damaged = records[records["Is_Normal"] == 0]
    damaged_val, damaged_test = split_train_test_by_id(
        damaged, test_ratio=0.70, column="Path_ID"
    )
    val_idx = np.concatenate((val_healthy, damaged_val.index.to_numpy()))
    test_idx = np.concatenate((test_healthy, damaged_test.index.to_numpy()))

    def read_signal(record):
        signal = extract_vibration_from_mat(record["Path"])
        if signal.size < 131_072:
            raise ValueError(f"Sygnał krótszy niż 131072 próbek: {record['Path']}")
        return [signal[:131_072].astype(np.float32, copy=False)]

    feature_columns = (
        ("RPM", "Torque_Nm", "Force_N") if include_operating_conditions else ()
    )
    return prepare_dsp_splits(
        records,
        train_idx,
        val_idx,
        test_idx,
        read_signal,
        ("Vibration",),
        fs=Fs,
        decimation_factor=32,
        fault_frequencies=_paderborn_fault_frequencies,
        feature_columns=feature_columns,
        requested=requested,
    )


def _format_result(representations, mode):
    return (
        representations["train"][mode],
        representations["val"][mode],
        representations["test"][mode],
        representations["val"]["labels"],
        representations["test"]["labels"],
    )


def get_paderborn_data(
    filepath: Path = PADERBORN_ROOT,
    use_fft: bool = False,
    include_operating_conditions: bool = False,
):
    """Return scaled envelope features, or SES inputs when use_fft=True."""
    mode = "ses" if use_fft else "features"
    data = _load_paderborn_representations(
        filepath, include_operating_conditions, requested=(mode,)
    )
    return _format_result(data, mode)


def get_paderborn_stft_data(filepath: Path = PADERBORN_ROOT):
    """Return fixed-size (N, 1, 32, 128) log-power STFT inputs."""
    data = _load_paderborn_representations(filepath, requested=("stft",))
    return _format_result(data, "stft")


def get_paderborn_lstm_data(filepath: Path = PADERBORN_ROOT):
    """Return STFT frame sequences with shape (N, 128, 32)."""
    data = _load_paderborn_representations(filepath, requested=("sequence",))
    return _format_result(data, "sequence")


def get_paderborn_representations(filepath: Path = PADERBORN_ROOT):
    """Return all train/validation/test DSP representations in one pass."""
    data = _load_paderborn_representations(filepath)
    return {
        mode: _format_result(data, mode)
        for mode in ("features", "ses", "stft", "sequence", "kurtogram")
    }
