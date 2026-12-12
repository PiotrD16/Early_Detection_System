import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing.dsp_dataset import prepare_dsp_splits

Fs = 20_000
BASE_DIR = Path(__file__).resolve().parent
PATHDIR_TEST1 = BASE_DIR.parent.parent / "datasets" / "Nasa_Bearing" / "1st_test" / "1st_test"
PATHDIR_TEST2 = BASE_DIR.parent.parent / "datasets" / "Nasa_Bearing" / "2nd_test" / "2nd_test"
PATHDIR_TEST3 = BASE_DIR.parent.parent / "datasets" / "Nasa_Bearing" / "3rd_test" / "4th_test" / "txt"
TEST_PATHS = {1: PATHDIR_TEST1, 2: PATHDIR_TEST2, 3: PATHDIR_TEST3}
BEARING_COLUMNS = {
    1: {"B1": 0, "B2": 2, "B3": 4, "B4": 6},
    2: {"B1": 0, "B2": 1, "B3": 2, "B4": 3},
    3: {"B1": 0, "B2": 1, "B3": 2, "B4": 3},
}


def _validate_test_number(no_test: int):
    if not isinstance(no_test, int) or isinstance(no_test, bool) or no_test not in TEST_PATHS:
        raise ValueError("no_test musi być liczbą 1, 2 lub 3.")


def _nasa_fault_frequencies(_record):
    rpm = 2000.0
    shaft_frequency = rpm / 60.0
    balls, pitch_diameter, ball_diameter = 16, 2.815, 0.331
    ratio = (ball_diameter / pitch_diameter) * np.cos(np.deg2rad(15.171))
    return {
        "BPFO": (balls / 2.0) * shaft_frequency * (1.0 - ratio),
        "BPFI": (balls / 2.0) * shaft_frequency * (1.0 + ratio),
    }


def _load_nasa_representations(
    no_test: int = 2,
    bearing: str = "B1",
    filepath: Path | None = None,
    requested=("features", "ses", "stft", "sequence"),
):
    _validate_test_number(no_test)
    if bearing not in BEARING_COLUMNS[no_test]:
        raise ValueError(f"Łożysko {bearing!r} nie występuje w teście {no_test}.")
    root = Path(filepath) if filepath is not None else TEST_PATHS[no_test]
    if not root.exists():
        raise FileNotFoundError(f"Brak katalogu NASA: {root}")

    files = sorted(
        file for file in root.iterdir()
        if file.is_file() and not file.name.startswith(".")
    )
    records = pd.DataFrame(
        {
            "Path": files,
            "Timestamp": [
                datetime.datetime.strptime(file.name, "%Y.%m.%d.%H.%M.%S")
                for file in files
            ],
        }
    ).sort_values("Timestamp").reset_index(drop=True)
    records["Is_Normal"] = (np.arange(len(records)) < 530).astype(np.int64)
    train_idx = np.arange(min(350, len(records)))
    val_idx = np.arange(350, min(600, len(records)))
    test_idx = np.arange(600, len(records))

    column_index = BEARING_COLUMNS[no_test][bearing]

    def read_signal(record):
        frame = pd.read_csv(
            record["Path"], sep="\t", header=None, usecols=[column_index]
        )
        return [frame.iloc[:, 0].to_numpy(dtype=np.float32)]

    return prepare_dsp_splits(
        records,
        train_idx,
        val_idx,
        test_idx,
        read_signal,
        [bearing],
        fs=Fs,
        decimation_factor=10,
        fault_frequencies=_nasa_fault_frequencies,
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


def get_nasa_data(
    no_test: int = 2,
    bearing: str = "B1",
    filepath: Path | None = None,
    use_fft: bool = False,
):
    """Return scaled envelope features, or SES inputs when use_fft=True."""
    mode = "ses" if use_fft else "features"
    data = _load_nasa_representations(
        no_test, bearing, filepath, requested=(mode,)
    )
    return _format_result(data, mode)


def get_nasa_stft_data(
    no_test: int = 2,
    bearing: str = "B1",
    filepath: Path | None = None,
    nperseg: int = 256,
    noverlap: int = 128,
):
    """Return fixed-size (N, 1, 32, 128) log-power STFT inputs."""
    data = _load_nasa_representations(
        no_test, bearing, filepath, requested=("stft",)
    )
    return _format_result(data, "stft")


def get_nasa_lstm_data(
    no_test: int = 2, bearing: str = "B1", filepath: Path | None = None
):
    """Return STFT frame sequences with shape (N, 128, 32)."""
    data = _load_nasa_representations(
        no_test, bearing, filepath, requested=("sequence",)
    )
    return _format_result(data, "sequence")


def get_nasa_representations(
    no_test: int = 2, bearing: str = "B1", filepath: Path | None = None
):
    """Return all four train/validation/test DSP representations in one pass."""
    data = _load_nasa_representations(no_test, bearing, filepath)
    return {
        mode: _format_result(data, mode)
        for mode in ("features", "ses", "stft", "sequence", "kurtogram")
    }
