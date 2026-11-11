import torch
import torch.nn as nn

device = "cuda" if torch.cuda.is_available() else "cpu"

class MLP_Architecture(nn.Module):

    def __init__(self, features_in: int, feautes_out: int, latent: int, hidden: int):
        super().__init__()

        self.features_in = features_in
        self.feautes_out = feautes_out
        self.latent = latent
        self.hidden = hidden

        self.forward = nn.Sequential(
            nn.Linear(self.features_in, self.hidden),
            nn.BatchNorm1d(self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, self.latent),
            nn.BatchNorm1d(self.latent),
            nn.GELU()
        )

        self.backward = nn.Sequential(
            nn.Linear(self.latent, self.hidden),
            nn.BatchNorm1d(self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, self.feautes_out),
        )