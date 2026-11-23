import torch
import torch.nn as nn

class LSTM_Autoencoder(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        latent_dim: int = 8,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.enc_lstm1 = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.enc_lstm2 = nn.LSTM(hidden_dim, latent_dim, batch_first=True)

        self.dec_lstm1 = nn.LSTM(latent_dim, hidden_dim, batch_first=True)
        self.dec_lstm2 = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)

        self.output_layer = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        out, _ = self.enc_lstm1(x)
        _, (h_n, _) = self.enc_lstm2(out)
        latent = h_n[-1]

        repeated_latent = latent.unsqueeze(1).repeat(1, seq_len, 1)

        out, _ = self.dec_lstm1(repeated_latent)
        out, _ = self.dec_lstm2(out)

        x_recon = self.output_layer(out)
        return x_recon

    def compute_loss(self, x: torch.Tensor) -> torch.Tensor:
        x_recon = self.forward(x)
        return torch.mean((x - x_recon) ** 2, dim=(1, 2))