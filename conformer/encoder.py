"""Conformer encoder: convolutional subsampling + N Conformer blocks."""

import torch
import torch.nn as nn
from torch import Tensor

from .attention import RelPositionalEncoding
from .conformer_block import ConformerBlock
from .subsampling import Conv2dSubsampling


def make_valid_mask(lengths: Tensor, max_len: int | None = None) -> Tensor:
    """Return a [B, T] bool mask, True for positions < length."""
    if max_len is None:
        max_len = int(lengths.max())
    return torch.arange(max_len, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)


class ConformerEncoder(nn.Module):
    """Conformer encoder.

    Takes log-mel features [B, T, input_dim] and lengths [B], returns
    encoder outputs [B, T', d_model] and output lengths [B] with T' ~ T/4.
    """

    def __init__(
        self,
        input_dim: int = 80,
        d_model: int = 144,
        num_heads: int = 4,
        num_layers: int = 16,
        conv_kernel_size: int = 32,
        ffn_expansion: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.subsampling = Conv2dSubsampling(input_dim, d_model, dropout)
        self.pos_enc = RelPositionalEncoding(d_model)
        self.blocks = nn.ModuleList(
            ConformerBlock(d_model, num_heads, conv_kernel_size, ffn_expansion, dropout)
            for _ in range(num_layers)
        )

    def forward(self, features: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        x, out_lengths = self.subsampling(features, lengths)
        mask = make_valid_mask(out_lengths, x.size(1))
        pos_emb = self.pos_enc(x.size(1), x.device, x.dtype)
        for block in self.blocks:
            x = block(x, pos_emb, mask)
        return x, out_lengths
