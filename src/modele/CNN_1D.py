import torch.nn as nn
import torch

class CNN_1D(nn.Module):
    """
    Class for 1D CNN Autoencoder
    It goes through the spectrum of the signal (after FFT) and tries to reconstruct the spectrum
    It takes:
        a) n_features_in: number of input features (it should be 1)
        b) hidden: number of neurons in a hidden layer
    """
    def __init__(self, n_features_in: int = 1, hidden:int = 16):
        super(CNN_1D, self).__init__()

        self.encode = nn.Sequential(
            nn.Conv1d(in_channels=n_features_in, out_channels=hidden, kernel_size=5, padding=2, stride=1),
            nn.BatchNorm1d(num_features=hidden),
            nn.GELU()
        )

        self.decode = nn.Sequential(
            nn.Conv1d(in_channels=hidden, out_channels=n_features_in, kernel_size=5, padding=2, stride=1)
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv1d):
            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wynik1 = self.encode(x)
        wynik2 = self.decode(wynik1)
        return wynik2

    def compute_loss(self, X: torch.Tensor) -> torch.Tensor:
        results = self.forward(X)
        return torch.mean((X - results) ** 2, dim=(1, 2))