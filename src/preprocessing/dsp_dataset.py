from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from preprocessing.dsp_pipeline import (
    ar_prewhitening,
    compute_log_spectrogram,
    compute_squared_envelope_and_ses,
    extract_envelope_features,
    find_optimal_band_from_reference,
)

SES_POINTS = 256


def prepare_dsp_splits(
    records: pd.DataFrame,
    train_indices: Sequence[int],
    val_indices: Sequence[int],
    test_indices: Sequence[int],
    signal_reader: Callable[[pd.Series], Sequence[np.ndarray]],
    channel_names: Sequence[str],
    fs: int,
    decimation_factor: int,
    fault_frequencies: Callable[[pd.Series], dict | None] | None = None,
    feature_columns: Sequence[str] = (),
    requested: Sequence[str] = ("features", "ses", "stft", "sequence"),
):
    """Build train-fitted features, SES, STFT images and STFT-frame sequences."""
    partitions = {
        "train": np.asarray(train_indices, dtype=np.int64),
        "val": np.asarray(val_indices, dtype=np.int64),
        "test": np.asarray(test_indices, dtype=np.int64),
    }
    if not len(partitions["train"]) or not len(partitions["val"]):
        raise ValueError("Podział musi zawierać co najmniej próbki Train i Val.")
    valid_modes = {"features", "ses", "stft", "kurtogram", "sequence"}
    requested = set(requested)
    if not requested or not requested.issubset(valid_modes):
        raise ValueError(f"requested musi być podzbiorem {sorted(valid_modes)}.")
    if "kurtogram" in requested:
        requested.remove("kurtogram")
        requested.add("stft")
    need_envelope = bool(requested & {"features", "ses"})
    need_spectrogram = bool(requested & {"stft", "sequence"})

    reference_indices = partitions["val"]
    if len(reference_indices) > 24:
        reference_indices = reference_indices[
            np.linspace(0, len(reference_indices) - 1, 24, dtype=np.int64)
        ]
    reference_signals = []
    for index in reference_indices:
        signals = signal_reader(records.iloc[int(index)])
        if len(signals) != len(channel_names):
            raise ValueError("Liczba kanałów sygnału nie zgadza się z channel_names.")
        reference_signals.extend(signals)
    common_low, common_high = find_optimal_band_from_reference(reference_signals, fs)

    per_split = {}
    for split_name, indices in partitions.items():
        feature_rows = []
        ses_rows = []
        stft_rows = []
        sequence_rows = []
        labels = []

        for index in indices:
            record = records.iloc[int(index)]
            raw_signals = signal_reader(record)
            if len(raw_signals) != len(channel_names):
                raise ValueError("Liczba kanałów sygnału nie zgadza się z channel_names.")

            row_features = {name: record[name] for name in feature_columns}
            sample_ses = []
            sample_spectrograms = []
            fault_freqs = fault_frequencies(record) if fault_frequencies else None
            for name, raw_signal in zip(channel_names, raw_signals):
                whitened = ar_prewhitening(raw_signal, order=20)
                if need_spectrogram:
                    sample_spectrograms.append(
                        compute_log_spectrogram(whitened, fs, max_freq=5000.0)
                    )

                if need_envelope:
                    envelope_dec, ses_freqs, ses_amps = compute_squared_envelope_and_ses(
                        whitened,
                        fs,
                        common_low,
                        common_high,
                        decimation_factor=decimation_factor,
                        max_ses_freq=1000.0,
                    )
                    if "features" in requested:
                        features = extract_envelope_features(
                            envelope_dec, ses_freqs, ses_amps, fault_freqs=fault_freqs
                        )
                        row_features.update(
                            {f"{name}_{key}": value for key, value in features.items()}
                        )
                    if "ses" in requested:
                        ses_grid = np.linspace(0.0, 1000.0, SES_POINTS, dtype=np.float32)
                        ses_interp = np.interp(ses_grid, ses_freqs, ses_amps)
                        sample_ses.append(
                            np.log10(np.maximum(ses_interp, 0) + 1e-10).astype(
                                np.float32
                            )
                        )

            if "features" in requested:
                feature_rows.append(row_features)
            if "ses" in requested:
                ses_rows.append(np.stack(sample_ses))
            if "stft" in requested:
                stft_rows.append(np.stack(sample_spectrograms))
            if "sequence" in requested:
                sample_frames = np.stack(sample_spectrograms).transpose(2, 0, 1)
                sequence_rows.append(
                    sample_frames.reshape(sample_frames.shape[0], -1)
                )
            labels.append(int(record["Is_Normal"] == 0))

        per_split[split_name] = {"labels": np.asarray(labels, dtype=np.int64)}
        if "features" in requested:
            per_split[split_name]["features"] = pd.DataFrame(feature_rows).to_numpy(
                dtype=np.float64
            )
        if "ses" in requested:
            per_split[split_name]["ses"] = np.asarray(ses_rows, dtype=np.float32)
        if "stft" in requested:
            per_split[split_name]["stft"] = np.asarray(stft_rows, dtype=np.float32)
        if "sequence" in requested:
            per_split[split_name]["sequence"] = np.asarray(
                sequence_rows, dtype=np.float32
            )

    if "features" in requested:
        feature_scaler = StandardScaler()
        per_split["train"]["features"] = feature_scaler.fit_transform(
            per_split["train"]["features"]
        )
        for split_name in ("val", "test"):
            per_split[split_name]["features"] = feature_scaler.transform(
                per_split[split_name]["features"]
            )

    if "ses" in requested:
        ses_min = float(np.min(per_split["train"]["ses"]))
        ses_range = max(
            float(np.max(per_split["train"]["ses"])) - ses_min, 1e-12
        )
    if "stft" in requested:
        stft_min = float(np.min(per_split["train"]["stft"]))
        stft_range = max(
            float(np.max(per_split["train"]["stft"])) - stft_min, 1e-12
        )
    if "sequence" in requested:
        sequence_min = float(np.min(per_split["train"]["sequence"]))
        sequence_range = max(
            float(np.max(per_split["train"]["sequence"])) - sequence_min, 1e-12
        )
    for split_name in ("train", "val", "test"):
        part = per_split[split_name]
        if "ses" in requested:
            part["ses"] = (part["ses"] - ses_min) / ses_range
        if "stft" in requested:
            part["stft"] = (part["stft"] - stft_min) / stft_range
        if "sequence" in requested:
            part["sequence"] = (part["sequence"] - sequence_min) / sequence_range
        for key in requested:
            part[key] = np.asarray(part[key], dtype=np.float32)
        if "stft" in requested:
            part["kurtogram"] = part["stft"]

    return per_split
