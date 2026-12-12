import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.linalg import solve_toeplitz
from scipy.signal import (
    butter,
    detrend,
    get_window,
    hilbert,
    lfilter,
    resample_poly,
    sosfiltfilt,
    stft,
)


def ar_prewhitening(signal: np.ndarray, order: int = 20) -> np.ndarray:
    """Usuwa przewidywalne składowe okresowe (wały, koła zębate) za pomocą filtra AR.

    Zwraca sygnał rezydualny zawierający głównie uderzenia łożysk i szum tła.
    """
    sig = detrend(signal.astype(np.float64), type="linear")

    # Autokorelacja sygnału i rozwiązanie równań Yule'a-Walkera (metoda Toeplitza)
    acf = np.correlate(sig, sig, mode="full")
    mid = len(acf) // 2
    r = acf[mid : mid + order + 1].copy()
    r[0] *= 1.0 + 1e-6  # Regularyzacja chroniąca przed osobliwością macierzy

    ar_params = solve_toeplitz(r[:-1], r[1:])
    filter_coeffs = np.concatenate(([1.0], -ar_params))

    residual = lfilter(filter_coeffs, [1.0], sig)
    residual[:order] = 0.0  # Wygaszenie stanu nieustalonego na starcie filtra
    return residual


def compute_kurtogram_band(
    signal: np.ndarray,
    fs: int,
    window_sizes: tuple = (16, 32, 64, 128, 256),
    min_freq: float = 500.0,
):
    """Wyznacza optymalne pasmo rezonansowe (fc, df) o najwyższej kurtozie widmowej

    oraz buduje macierz 2D Kurtozy Widmowej (do analizy i ew. wejścia 2D-CNN).
    """
    best_sk = -np.inf
    best_fc = fs / 4.0
    best_df = fs / 16.0
    sk_maps = []

    # Wspólna siatka częstotliwościowa (dla najdłuższego okna) pod jednolity obraz 2D
    target_nfft = max(window_sizes)
    target_freqs = rfftfreq(target_nfft, d=1.0 / fs)

    for win_len in window_sizes:
        _, _, zxx = stft(
            signal,
            fs=fs,
            window="hann",
            nperseg=win_len,
            noverlap=win_len // 2,
            nfft=win_len,
        )
        freqs = rfftfreq(win_len, d=1.0 / fs)
        mag_sq = np.abs(zxx) ** 2

        # Definicja kurtozy widmowej Antoniego dla zespolonego STFT: E[|X|^4] / (E[|X|^2]^2) - 2
        mean_p2 = np.mean(mag_sq**2, axis=1)
        mean_p1_sq = np.mean(mag_sq, axis=1) ** 2 + 1e-12
        sk = (mean_p2 / mean_p1_sq) - 2.0

        # Wykluczamy bardzo niskie częstotliwości (poniżej min_freq) oraz okolice Nyquista
        valid_mask = (freqs >= min_freq) & (freqs <= (fs / 2.0) * 0.9)
        if np.any(valid_mask):
            idx_local = np.argmax(sk[valid_mask])
            max_sk_val = sk[valid_mask][idx_local]
            if max_sk_val > best_sk:
                best_sk = float(max_sk_val)
                best_fc = float(freqs[valid_mask][idx_local])
                best_df = float(fs / win_len)

        # Interpolacja poziomu do wspólnej szerokości -> regularna macierz 2D Kurtogramu
        sk_interp = np.interp(target_freqs, freqs, sk)
        sk_maps.append(sk_interp)

    kurtogram_2d = np.array(sk_maps, dtype=np.float32)  # [liczba_skal, pasma_freq]

    # Wyznaczamy bezpieczne granice filtra pasmowego [f_low, f_high]
    f_low = max(100.0, best_fc - best_df / 2.0)
    f_high = min(fs / 2.0 - 100.0, best_fc + best_df / 2.0)
    if f_high - f_low < 200.0:
        f_low = max(100.0, best_fc - 500.0)
        f_high = min(fs / 2.0 - 100.0, best_fc + 500.0)

    return (best_fc, best_df, f_low, f_high), kurtogram_2d


def compute_squared_envelope_and_ses(
    signal: np.ndarray,
    fs: int,
    f_low: float,
    f_high: float,
    decimation_factor: int = 10,
    max_ses_freq: float = 1000.0,
):
    """Filtruje pasmowo w (f_low, f_high), wylicza kwadrat obwiedni Hilberta,

    decymuje sygnał i oblicza Widmo Kwadratu Obwiedni (SES).
    """
    # 1. Filtracja pasmowoprzepustowa (zerowe przesunięcie fazowe)
    sos = butter(4, [f_low, f_high], btype="bandpass", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, signal)

    # 2. Kwadrat obwiedni Hilberta (wg Randall & Antoni 2011 ma czystsze widmo niż |z(t)|)
    analytic = hilbert(filtered)
    sq_envelope = np.abs(analytic) ** 2
    sq_envelope_ac = sq_envelope - np.mean(sq_envelope)

    # 3. Decymacja próbkowania (bezpieczna wielomianowa zamiast niestabilnego IIR)
    if decimation_factor > 1:
        sq_env_dec = resample_poly(sq_envelope_ac, up=1, down=decimation_factor)
        fs_dec = fs / decimation_factor
    else:
        sq_env_dec = sq_envelope_ac
        fs_dec = float(fs)

    # 4. Widmo Kwadratu Obwiedni (SES) w niskim paśmie [0, max_ses_freq]
    window = get_window("hann", len(sq_env_dec))
    ses_amps = np.abs(rfft(sq_env_dec * window)) * (2.0 / window.sum())
    ses_freqs = rfftfreq(len(sq_env_dec), d=1.0 / fs_dec)

    mask = ses_freqs <= max_ses_freq
    return sq_env_dec.astype(np.float32), ses_freqs[mask], ses_amps[mask].astype(np.float32)