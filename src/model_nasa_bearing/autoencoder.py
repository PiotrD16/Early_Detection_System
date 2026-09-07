import torch.nn

class AnomalyAutoencoder(torch.nn.Module):
    def __init__(self):
        super(AnomalyAutoencoder, self).__init__()

        self.encoder = torch.nn.Sequential(torch.nn.Linear(1024, 128), torch.nn.ReLU(), torch.nn.Linear(128, 32), torch.nn.ReLU())
        self.decoder = torch.nn.Sequential(torch.nn.Linear(32, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1024), torch.nn.Sigmoid())

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x