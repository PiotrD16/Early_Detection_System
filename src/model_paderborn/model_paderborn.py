import torch
import torch.nn as nn

class PaderbornAutoEncoder(nn.Module):
    def __init__(self):
        super(PaderbornAutoEncoder, self).__init__()

        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
            )
        
        self.fc_enc = nn.Linear(64 * 128, 256)
        self.fc_dec = nn.Linear(256, 64 * 128)

        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(in_channels=64, out_channels=32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(in_channels=32, out_channels=16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(in_channels=16, out_channels=1, kernel_size=3, stride=2, padding=1)
        )

    def forward(self, x):
        batch_size = x.size(0)
        x = x.view(batch_size, 1, 1024)
        x = self.encoder(x)
        
        x = x.view(batch_size, -1) 
        x = self.fc_enc(x)         
        x = self.fc_dec(x)         

        x = x.view(batch_size, 64, 128)
        x = self.decoder(x)
        x = x.view(batch_size, 1024)
        
        return x