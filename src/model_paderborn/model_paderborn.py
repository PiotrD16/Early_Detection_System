import torch
import torch.nn as nn

class PaderbornFeatureAE(nn.Module):
    def __init__(self):
        super(PaderbornFeatureAE, self).__init__()
        
        # Wejście: 8 cech diagnostycznych
        self.encoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 4), # Wąskie gardło: kompresja do 4 cech ukrytych
            nn.ReLU()
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 8)  # Rekonstrukcja wektora 8 cech
        )

    def forward(self, x):
        # Oczekuje wejścia (Batch, 8)
        x = self.encoder(x)
        x = self.decoder(x)
        return x