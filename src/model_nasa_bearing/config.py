from __future__ import annotations
from dataclasses import dataclass, fields
from pathlib import Path

@dataclass(frozen=True)
class SpectrumConfig:
    """ Parametry przetwarzania sygnału -> widmo FFT """
    fs: int = 20_000
    window_size: int = 2048
    hop_size: int = 1024
    channel_index: int = 4

    @property
    def n_bins(self) -> int:
        return self.window_size // 2

@dataclass(frozen=True)
class TrainingConfig:
    """ Parametry uczenia autoenkodera """
    healthy_file_count: int = 151
    val_file_count: int = 30
    epochs: int = 50
    patience: int = 10
    batch_size: int = 32
    learning_rate: float = 1e-3
    bottleneck: int = 32
    treshold_percentile: float = 99.0

@dataclass(frozen=True)
class PathsConfig:
    """Ścieżki do danych i artefaktów."""
    dataset_dir: Path = Path(
        r"C:\Users\piotr\Desktop\Praca_Inżynierska\datasets"
        r"\Nasa_Bearing\1st_test\1st_test"
    )
    output_dir: Path = Path("artifacts")

    def model_file(self, channel_index: int) -> Path:
        return self.output_dir / f"model_channel_{channel_index + 1}.pt"

    def scaler_file(self, channel_index: int) -> Path:
        return self.output_dir / f"scaler_channel_{channel_index + 1}.gz"

    def meta_file(self, channel_index: int) -> Path:
        return self.output_dir / f"meta_channel_{channel_index + 1}.json"

    def failure_curve_file(self, channel_index: int) -> Path:
        return self.output_dir / f"failure_curve_ch{channel_index + 1}.png"