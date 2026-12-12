from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing.dsp_dataset import prepare_dsp_splits
from train_test_split.crc32_splitter import split_train_test_by_id

BASE_DIR = Path(__file__).resolve().parent
MAFAULDA_ROOT = BASE_DIR.parent.parent / "datasets" / "MaFaulDa" / "mafaulda"
NORMAL_DIR = MAFAULDA_ROOT / "normal"
IMBALANCE_DIR = MAFAULDA_ROOT / "imbalance"
MISALIGNMENT_H_DIR = MAFAULDA_ROOT / "horizontal-misalignment"
UNDERHANG_DIR = MAFAULDA_ROOT / "underhang"
OVERHANG_DIR = MAFAULDA_ROOT / "overhang"
VERTICAL_MISALIGNMENT_DIR = MAFAULDA_ROOT / "vertical-misalignment"

Fs = 50_000
SAMPLE_COUNT = 131_072
AXIS_NAMES = [
    "Underhang_Axial",
    "Underhang_Radial",
    "Underhang_Tangential",
]


def _mafaulda_splits(records: pd.DataFrame):
    healthy = records[records["Is_Normal"] == 1].sample(
        frac=1, random_state=42
    )
    train_count = int(len(healthy) * 0.70)
    val_count = int(len(healthy) * 0.15)
    train = healthy.index.to_numpy()
    healthy_val = healthy.iloc[train_count : train_count + val_count].index.to_numpy()
    healthy_test = healthy.iloc[train_count + val_count :].index.to_numpy()
    train = healthy.iloc[:train_count].index.to_numpy()

    anomalies = records[records["Is_Normal"] == 0]
    anomaly_val, anomaly_test = split_train_test_by_id(
        anomalies, test_ratio=0.70, column="Path_ID"
    )
    val = np.concatenate((healthy_val, anomaly_val.index.to_numpy()))
    test = np.concatenate((healthy_test, anomaly_test.index.to_numpy()))
    return train, val, test


def _load_mafaulda_representations(
    requested=("features", "ses", "stft", "sequence")
):
    if not MAFAULDA_ROOT.exists():
        raise FileNotFoundError(f"Nie znaleziono zbioru MAFAULDA: {MAFAULDA_ROOT}")
    files = sorted(
        file
        for file in MAFAULDA_ROOT.rglob("*.csv")
        if file.is_file()
        and not any(part.startswith(".") for part in file.relative_to(MAFAULDA_ROOT).parts)
    )
    records = pd.DataFrame(
        {
            "Path": files,
            "Path_ID": [str(file.relative_to(MAFAULDA_ROOT)) for file in files],
            "Is_Normal": [
                int("normal" in {part.lower() for part in file.relative_to(MAFAULDA_ROOT).parts})
                for file in files
            ],
            "Rotation_Frequency": [
                float(file.stem) if file.stem.replace(".", "", 1).isdigit() else np.nan
                for file in files
            ],
        }
    )
    train_idx, val_idx, test_idx = _mafaulda_splits(records)

    def read_signal(record):
        frame = pd.read_csv(
            record["Path"],
            sep=",",
            header=None,
            usecols=[1, 2, 3],
            nrows=SAMPLE_COUNT,
        )
        if len(frame) < SAMPLE_COUNT:
            raise ValueError(f"Sygnał jest krótszy niż {SAMPLE_COUNT}: {record['Path']}")
        values = frame.to_numpy(dtype=np.float32, copy=False).T
        if not np.isfinite(values).all():
            raise ValueError(f"Sygnał zawiera niefinitywne wartości: {record['Path']}")
        return list(values)

    return prepare_dsp_splits(
        records,
        train_idx,
        val_idx,
        test_idx,
        read_signal,
        AXIS_NAMES,
        fs=Fs,
        decimation_factor=25,
        feature_columns=("Rotation_Frequency",),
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


def get_mafaulda_data(use_fft: bool = False):
    """Return scaled envelope features, or SES inputs when use_fft=True."""
    mode = "ses" if use_fft else "features"
    data = _load_mafaulda_representations(requested=(mode,))
    return _format_result(data, mode)


def get_mafaulda_stft_data():
    """Return three-axis (N, 3, 32, 128) log-power STFT inputs."""
    data = _load_mafaulda_representations(requested=("stft",))
    return _format_result(data, "stft")


def get_mafaulda_lstm_data():
    """Return STFT frame sequences with shape (N, 128, 96)."""
    data = _load_mafaulda_representations(requested=("sequence",))
    return _format_result(data, "sequence")


def get_mafaulda_representations():
    """Return all train/validation/test DSP representations in one pass."""
    data = _load_mafaulda_representations()
    return {
        mode: _format_result(data, mode)
        for mode in ("features", "ses", "stft", "sequence", "kurtogram")
    }
