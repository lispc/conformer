"""Convolutional subsampling frontend (4x time reduction)."""

import torch
import torch.nn as nn
from torch import Tensor


def _conv_out(n: Tensor) -> Tensor:
    """Output length of one Conv2d layer with kernel 3, stride 2, no padding."""
    return (n - 3) // 2 + 1


class Conv2dSubsampling(nn.Module):
    """Two stride-2 Conv2d layers, reducing time resolution by a factor of ~4.

    Input:  features [B, T, F]
    Output: [B, T', d_model] with T' = ((T - 3) // 2 + 1 - 3) // 2 + 1
    """

    def __init__(self, input_dim: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, d_model, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Conv2d(d_model, d_model, kernel_size=3, stride=2),
            nn.ReLU(),
        )
        freq_out = int(_conv_out(_conv_out(torch.tensor(input_dim))))
        self.out = nn.Linear(d_model * freq_out, d_model)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def output_lengths(lengths: Tensor) -> Tensor:
        return _conv_out(_conv_out(lengths))

    def forward(self, x: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        x = x.unsqueeze(1)  # [B, 1, T, F]
        x = self.conv(x)  # [B, d, T', F']
        b, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, t, c * f)
        x = self.dropout(self.out(x))
        return x, self.output_lengths(lengths)
