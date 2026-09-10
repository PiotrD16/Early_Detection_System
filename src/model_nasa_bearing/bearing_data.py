""" Wczytywanie plikow i konwersja sygnału na widmo FFT """
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.fft import fft

from config import SpectrumConfig

class BearingFileIndex:
    """Odnajduje i sortuje chronologicznie pliki pomiarowe NASA IMS.

    Format nazw: YYYY.MM.DD.HH.MM.SS (ewentualnie z rozszerzeniem .txt).
    Sortowanie leksykalne jest równoważne sortowaniu chronologicznemu,
    ponieważ wszystkie pola są zero-padded.
    """

    _PATTERN = re.compile(r"^\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}(\.txt)?$")

    def __init__(self, root: Path):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Katalog nie istnieje: {self.root}")

    def files(self) -> list[Path]:
        files = [
            f for f in sorted(self.root.iterdir())
            if f.is_file() and self._PATTERN.match(f.name)
        ]
        if not files:
            raise RuntimeError(f"Nie znaleziono plików pomiarowych w {self.root}")
        return files

class SignalLoader:
    """ Wczytuje 1 kanal z pliku """

    def __init__(self, channel_index: int):
        self.channel_index = channel_index

    def load(self, path: Path) -> np.ndarray:
        df = pd.read_csv(path, sep="\t", header=None)
        return df[self.channel_index].to_numpy(dtype=np.float32)

class SpectrumExtractor:
    """
    Zamienia sygnał czasowy na sekwencję widm amplitudowych (FFT).

    Dla każdego okna:
      1. usuwa składową stałą (DC offset),
      2. mnoży przez okno Hanna (redukcja spectral leakage),
      3. liczy FFT i zwraca amplitudy dla dodatnich częstotliwości.
    """

    def __init__(self, config: SpectrumConfig):
        self.config = config
        self._window = np.hanning(config.window_size)
        self._window_mean = float(self._window.mean())

    def transform(self, signal: np.ndarray) -> np.ndarray:
        n = self.config.window_size
        hop = self.config.hop_size
        spectra: list[np.ndarray] = []

        for start in range(0, len(signal) - n + 1, hop):
            chunk = signal[start:start + n].astype(np.float64)
            chunk = chunk - chunk.mean()
            y = fft(chunk * self._window)
            amps = (2.0 / (n * self._window_mean)) * np.abs(y[: n // 2])
            spectra.append(amps.astype(np.float32))

        return np.assarray(spectra, dtype=np.float32)

    def transform_many(self, signals: Iterable[np.ndarray]) -> np.ndarray:
        """ Uzyteczne gdy mamy liste sygnalow z wielu plikow """
        return np.vstack([self.transform(s) for s in signals])

class BearingSpectrumDataset:
    """Wysokopoziomowe API: pliki -> macierz widm gotowa do treningu.

    Ukrywa całą logikę: znajdź pliki, wczytaj kanał, policz FFT, złóż w macierz.
    """

    def __init__(
        self,
        paths: Path,
        channel_index: int,
        spectrum_config: SpectrumConfig,
    ):
        self._index = BearingFileIndex(paths)
        self._loader = SignalLoader(channel_index)
        self._extractor = SpectrumExtractor(spectrum_config)

    def file_list(self) -> list[Path]:
        return self._index.files()

    def build_from_files(self, files: Iterable[Path]) -> np.ndarray:
        signals = [self._loader.load(f) for f in files]
        return self._extractor.transform_many(signals)

    def build_from_file(self, path: Path) -> np.ndarray:
        return self._extractor.transform(self._loader.load(path))