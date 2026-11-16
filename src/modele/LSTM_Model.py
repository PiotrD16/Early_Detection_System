import torch
import torch.nn as nn

class LSTM_Model(nn.Module):
    def __init__(self):
        super().__init__()


    def forward(self, x: torch.Tensor) -> torch.Tensor:

    def init_weights(self, module):
        if isinstance(module, nn.LSTM):

            if module.bias is not None:
