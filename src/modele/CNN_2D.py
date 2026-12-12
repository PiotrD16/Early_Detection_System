import torch
import torch.nn as nn

class CNN_2D(nn.Module):
    """2D convolutional autoencoder supporting one or more input channels."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super(CNN_2D, self).__init__()

        self.padding = kernel_size // 2

        self.encode = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=self.padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(out_channels, out_channels*2, kernel_size, padding=self.padding),
            nn.BatchNorm2d(out_channels*2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=4, stride=4),
        )

        self.decode = nn.Sequential(
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False),
            nn.Conv2d(out_channels*2, out_channels, kernel_size, padding=self.padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(out_channels, in_channels, kernel_size, padding=self.padding),
        )

        self.apply(self.init_weights)

    def init_weights(self, module):
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_h, orig_w = x.shape[2], x.shape[3]

        z = self.encode(x)
        x_recon = self.decode(z)

        if x_recon.shape[2:] != (orig_h, orig_w):
            x_recon = nn.functional.interpolate(
                x_recon,
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            )

        return x_recon

    def mse_loss(self, x:torch.Tensor) -> torch.Tensor:
        if x is None:
            return None

        predictions = self.forward(x)
        return torch.mean((predictions - x)**2, dim=(1, 2, 3))