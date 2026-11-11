import torch
import torch.nn as nn

device = "cuda" if torch.cuda.is_available() else "cpu"

class MLP_Architecture(nn.Module):

    def __init__(self, n_features_in, latent: int = 3, hidden: int = 16):
        super().__init__()

        self.n_features_in = n_features_in
        self.latent = latent
        self.hidden = hidden

        self.encode = nn.Sequential(
            nn.Linear(self.n_features_in, self.hidden),
            nn.BatchNorm1d(self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, self.latent),
            nn.BatchNorm1d(self.latent),
            nn.GELU()
        )

        self.decode = nn.Sequential(
            nn.Linear(self.latent, self.hidden),
            nn.BatchNorm1d(self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, self.n_features_in),
        )

    def compute_mse_loss(self, x: torch.Tensor):
        predictions = self.forward(x)
        return torch.mean((predictions - x) ** 2)

    def forward(self, x: torch.Tensor):
        x = self.encode(x)
        x = self.decode(x)
        return x