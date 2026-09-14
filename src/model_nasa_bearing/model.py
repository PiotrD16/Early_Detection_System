import torch
import torch.nn as nn

class Conv1DAutoencoder(nn.Module):
    def __init__(self):
        super(Conv1DAutoencoder, self).__init__()
        
        # ENCODER: Wyciąga cechy za pomocą konwolucji 1D
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, stride=2, padding=1), # 1024 -> 512
            nn.ReLU(),
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1), # 512 -> 256
            nn.ReLU(),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1), # 256 -> 128
            nn.ReLU()
        )
        
        # Wąskie gardło (Latent Space) na warstwach gęstych dla 100% stabilności wymiarów
        # 64 kanały * 128 elementów = 8192
        self.fc_enc = nn.Linear(64 * 128, 64)
        self.fc_dec = nn.Linear(64, 64 * 128)
        
        # DECODER: Odtwarza sygnał za pomocą konwolucji tranponowanej
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(in_channels=64, out_channels=32, kernel_size=3, stride=2, padding=1, output_padding=1), # 128 -> 256
            nn.ReLU(),
            nn.ConvTranspose1d(in_channels=32, out_channels=16, kernel_size=3, stride=2, padding=1, output_padding=1), # 256 -> 512
            nn.ReLU(),
            nn.ConvTranspose1d(in_channels=16, out_channels=1, kernel_size=3, stride=2, padding=1, output_padding=1), # 512 -> 1024
            nn.Sigmoid()
        )

    def forward(self, x):
        batch_size = x.size(0)
        
        x = x.view(batch_size, 1, 1024)
        x = self.encoder(x)
        
        x = x.view(batch_size, -1) # (Batch, 8192)
        x = self.fc_enc(x)         # (Batch, 64)
        x = self.fc_dec(x)         # (Batch, 8192)

        x = x.view(batch_size, 64, 128)
        x = self.decoder(x)
        x = x.view(batch_size, 1024)
        
        return x