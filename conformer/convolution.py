"""Conformer convolution module."""

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ConvolutionModule(nn.Module):
    """LayerNorm -> pointwise Conv1d -> GLU -> depthwise Conv1d -> BatchNorm
    -> Swish -> pointwise Conv1d -> Dropout.

    Padded positions are zeroed before and after the convolutions so that
    padding never leaks into valid frames.
    """

    def __init__(self, d_model: int, kernel_size: int = 32, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pointwise1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.depthwise = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=d_model,
        )
        self.batchnorm = nn.BatchNorm1d(d_model)
        self.activation = nn.SiLU()
        self.pointwise2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """
        Args:
            x: [B, T, d_model]
            mask: [B, T] bool, True for valid (non-padded) positions
        """
        x = self.norm(x)
        if mask is not None:
            x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        x = x.transpose(1, 2)  # [B, d, T]
        x = self.glu(self.pointwise1(x))
        # the pointwise conv's bias makes padded frames nonzero again; re-mask
        # before the depthwise conv so padding cannot leak into valid frames
        if mask is not None:
            x = x.masked_fill(~mask.unsqueeze(1), 0.0)
        # even kernels shrink the output by one frame with padding=(k-1)//2;
        # left-pad by the deficit to keep the time dimension unchanged
        pad_left = (self.depthwise.kernel_size[0] - 1) - 2 * self.depthwise.padding[0]
        if pad_left > 0:
            x = F.pad(x, (pad_left, 0))
        x = self.depthwise(x)
        x = self.activation(self.batchnorm(x))
        x = self.pointwise2(x)
        x = x.transpose(1, 2)  # [B, T, d]
        if mask is not None:
            x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        return self.dropout(x)
