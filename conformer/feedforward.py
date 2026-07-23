"""Conformer feed-forward module (macaron FFN)."""

import torch.nn as nn
from torch import Tensor


class FeedForwardModule(nn.Module):
    """LayerNorm -> Linear(d, 4d) -> Swish -> Dropout -> Linear(4d, d) -> Dropout."""

    def __init__(self, d_model: int, expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * expansion),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * expansion, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)
