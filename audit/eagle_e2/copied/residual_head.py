import torch
from torch import nn
from torch.nn import functional as F


class ResidualHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout2d(0.1)
        self.hidden = nn.Conv2d(2304, 768, 1)
        self.output = nn.Conv2d(768, 768, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def residual(self, keys):
        return self.output(F.relu(self.hidden(self.dropout(keys))))

    def forward(self, tokens, keys):
        return F.normalize(tokens + self.residual(keys), dim=1)
