import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.linalg import solve_toeplitz
from scipy.ndimage import zoom
from scipy.signal import butter, detrend, get_window, hilbert, lfilter, resample_poly, sosfiltfilt, stft


def _resize_matrix(matrix: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if matrix.ndim != 2 or not matrix.size:
        raise ValueError("Wejściowa reprezentacja musi być niepustą macierzą 2D.")
    factors = (shape[0] / matrix.shape[0], shape[1] / matrix.shape[1])
    resized = zoom(matrix, factors, order=1, mode="nearest", prefilter=False)
    resized = resized[: shape[0], : shape[1]]
    if resized.shape != shape:
        resized = np.pad(
            resized,
            ((0, shape[0] - resized.shape[0]), (0, shape[1] - resized.shape[1])),
            mode="edge",
        )
    return resized.astype(np.float32)


def ar_prewhitening(signal: np.ndarray, order: int = 20) -> np.ndarray:
    """Return the residual of an order-p autoregressive whitening filter."""
    signal = np.asarray(signal, dtype=np.float64).reshape(-1)
    if signal.size <= order or order < 1:
        raise ValueError("Sygnał musi być dłuższy od dodatniego rzędu AR.")

    signal = detrend(signal, type="linear")
    spectrum = np.fft.rfft(signal, n=2 * signal.size)
    autocorrelation = np.fft.irfft(spectrum * spectrum.conjugate())[: order + 1]
    autocorrelation[0] *= 1.0 + 1e-8
    coefficients = solve_toeplitz(autocorrelation[:-1], autocorrelation[1:])
    residual = lfilter(np.r_[1.0, -coefficients], [1.0], signal)
    residual[:order] = 0.0
    return residual.astype(np.float32)


def _resize_kurtogram(kurtogram: np.ndarray, shape: tuple[int, int] = (32, 128)):
    """Interpolate a kurtogram to the fixed CNN-compatible spatial size."""
    return _resize_matrix(kurtogram, shape)


def compute_log_spectrogram(
    signal: np.ndarray,
    fs: int,
    max_freq: float = 5000.0,
    shape: tuple[int, int] = (32, 128),
) -> np.ndarray:
    """Return a fixed-size log-power STFT representation without dB labels."""
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    if signal.size < 2:
        raise ValueError("Sygnał musi zawierać co najmniej dwie próbki.")
    nperseg = min(512, signal.size)
    noverlap = min(3 * nperseg // 4, nperseg - 1)
    freqs, _, transform = stft(
        signal,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=max(512, nperseg),
        boundary=None,
    )
    mask = freqs <= min(max_freq, fs / 2)
    power = np.abs(transform[mask]) ** 2
    log_power = 10.0 * np.log10(power + 1e-12)
    return _resize_matrix(log_power, shape)


def compute_kurtogram_band(
    signal: np.ndarray,
    fs: int,
    window_sizes: tuple = (8, 16, 32),
    min_freq: float = 500.0,
):
    """Find the resonance band with maximum spectral kurtosis and return its map."""
    band, kurtogram, _ = _compute_kurtogram_band(
        signal, fs, window_sizes=window_sizes, min_freq=min_freq
    )
    return band, kurtogram


def _compute_kurtogram_band(
    signal: np.ndarray,
    fs: int,
    window_sizes: tuple = (8, 16, 32),
    min_freq: float = 500.0,
):
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    if fs <= 0 or any(size < 2 for size in window_sizes):
        raise ValueError("fs i rozmiary okien muszą być dodatnie.")
    best_sk = -np.inf
    best_fc = fs / 4.0
    best_df = fs / 16.0
    maps = []
    target_freqs = rfftfreq(max(window_sizes), d=1.0 / fs)

    for window_size in window_sizes:
        _, _, transform = stft(
            signal,
            fs=fs,
            window="hann",
            nperseg=window_size,
            noverlap=window_size // 2,
            nfft=window_size,
            boundary=None,
        )
        freqs = rfftfreq(window_size, d=1.0 / fs)
        power = np.abs(transform) ** 2
        mean_power = np.mean(power, axis=1)
        spectral_kurtosis = np.mean(power**2, axis=1) / (
            mean_power**2 + 1e-12
        ) - 2.0
        valid = (freqs >= min_freq) & (freqs <= fs * 0.45)
        if valid.any():
            valid_indices = np.flatnonzero(valid)
            finite_indices = valid_indices[np.isfinite(spectral_kurtosis[valid])]
            if finite_indices.size:
                best_index = finite_indices[
                    np.argmax(spectral_kurtosis[finite_indices])
                ]
            else:
                continue
            if spectral_kurtosis[best_index] > best_sk:
                best_sk = float(spectral_kurtosis[best_index])
                best_fc = float(freqs[best_index])
                best_df = fs / window_size
        maps.append(np.interp(target_freqs, freqs, spectral_kurtosis))

    kurtogram = _resize_kurtogram(np.asarray(maps, dtype=np.float32))
    best_df = max(best_df, 1500.0, 0.1 * fs)
    half_width = best_df / 2.0
    f_low = max(1.0, best_fc - half_width)
    f_high = min(fs / 2.0 - 1.0, best_fc + half_width)
    if f_high - f_low < best_df:
        if f_low <= 1.0:
            f_high = min(fs / 2.0 - 1.0, f_low + best_df)
        else:
            f_low = max(1.0, f_high - best_df)
    if f_high <= f_low:
        raise ValueError("Nie udało się wyznaczyć poprawnego pasma rezonansowego.")
    return (best_fc, best_df, f_low, f_high), kurtogram, best_sk


def find_optimal_band_from_reference(signals_list, fs: int):
    """Estimate one stable resonance band from validation-only reference signals."""
    signals = list(signals_list)
    if not signals:
        raise ValueError("Do wyznaczenia pasma potrzebne są sygnały walidacyjne.")

    ranked_bands = []
    for signal in signals:
        whitened = ar_prewhitening(signal, order=20)
        (center, bandwidth, low, high), _, best_sk = _compute_kurtogram_band(
            whitened, fs
        )
        if np.isfinite(best_sk):
            ranked_bands.append((best_sk, center, bandwidth, low, high))
    if not ranked_bands:
        raise ValueError("Nie udało się wyznaczyć kurtozy widmowej dla Val.")
    ranked_bands.sort(key=lambda result: result[0], reverse=True)
    top_count = max(1, int(np.ceil(len(ranked_bands) * 0.10)))
    selected = np.asarray(
        [(row[3], row[4]) for row in ranked_bands[:top_count]], dtype=np.float64
    )
    low, high = np.median(selected, axis=0)
    low, high = float(low), float(high)
    if not 0 < low < high < fs / 2:
        raise ValueError(f"Niepoprawne wspólne pasmo walidacyjne: {(low, high)}")
    return low, high


def compute_squared_envelope_and_ses(
    signal: np.ndarray,
    fs: int,
    f_low: float,
    f_high: float,
    decimation_factor: int = 10,
    max_ses_freq: float = 1000.0,
):
    """Calculate SES and return the decimated, unsquared Hilbert envelope."""
    if not 0 < f_low < f_high < fs / 2:
        raise ValueError("Pasmo filtra musi leżeć poniżej częstotliwości Nyquista.")
    if decimation_factor < 1:
        raise ValueError("decimation_factor musi być dodatni.")
    sos = butter(4, [f_low, f_high], btype="bandpass", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, np.asarray(signal, dtype=np.float64))
    ordinary_envelope = np.abs(hilbert(filtered))
    squared_envelope = ordinary_envelope**2
    squared_envelope -= np.mean(squared_envelope)
    if decimation_factor > 1:
        ses_signal = resample_poly(
            squared_envelope, up=1, down=decimation_factor
        )
        envelope_decimated = resample_poly(
            ordinary_envelope, up=1, down=decimation_factor
        )
    else:
        ses_signal = squared_envelope
        envelope_decimated = ordinary_envelope
    fs_decimated = fs / decimation_factor

    window = get_window("hann", len(ses_signal))
    ses_amps = np.abs(rfft(ses_signal * window)) * (2.0 / window.sum())
    ses_freqs = rfftfreq(len(ses_signal), d=1.0 / fs_decimated)
    mask = ses_freqs <= min(max_ses_freq, fs_decimated / 2)
    return (
        envelope_decimated.astype(np.float32),
        ses_freqs[mask].astype(np.float32),
        ses_amps[mask].astype(np.float32),
    )


def extract_envelope_features(
    envelope_dec: np.ndarray,
    ses_freqs: np.ndarray,
    ses_amps: np.ndarray,
    fault_freqs=None,
):
    """Extract filtered-signal moments, SES moments, and optional fault-band energy."""
    signal = np.asarray(envelope_dec, dtype=np.float64).reshape(-1)
    freqs = np.asarray(ses_freqs, dtype=np.float64).reshape(-1)
    amps = np.asarray(ses_amps, dtype=np.float64).reshape(-1)
    if not signal.size or freqs.size != amps.size:
        raise ValueError("Obwiednia i widmo SES muszą być niepuste i zgodne.")

    rms = float(np.sqrt(np.mean(signal**2)))
    peak = float(np.max(np.abs(signal)))
    mean_abs = float(np.mean(np.abs(signal)))
    centered = signal - signal.mean()
    std = signal.std() + 1e-12
    result = {
        "RMS": rms,
        "Kurtosis": float(np.mean((centered / std) ** 4) - 3.0),
        "Skewness": float(np.mean((centered / std) ** 3)),
        "Crest_Factor": peak / (rms + 1e-12),
        "Margin_Factor": peak / (np.mean(np.sqrt(np.abs(signal))) ** 2 + 1e-12),
        "Shape_Factor": rms / (mean_abs + 1e-12),
    }
    energy_weights = amps**2
    weight_sum = float(energy_weights.sum()) + 1e-12
    result["Freq_Centroid"] = float(np.sum(freqs * energy_weights) / weight_sum)
    result["Freq_RMS"] = float(np.sqrt(np.sum(freqs**2 * energy_weights) / weight_sum))

    if fault_freqs is not None:
        for fault, target in fault_freqs.items():
            target = float(target)
            tolerance = max(target * 0.03, 1.0 / max(len(signal), 1))
            band = np.abs(freqs - target) <= tolerance
            result[f"{fault}_Energy"] = float(np.sum(energy_weights[band]))
    return result
