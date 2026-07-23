"""A single Conformer block."""

import torch
import torch.nn as nn
from torch import Tensor

from .attention import MultiHeadedSelfAttentionModule
from .convolution import ConvolutionModule
from .feedforward import FeedForwardModule


class ConformerBlock(nn.Module):
    """FFN(0.5) -> MHSA -> Conv -> FFN(0.5) -> LayerNorm, all residual."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        conv_kernel_size: int = 32,
        ffn_expansion: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ffn1 = FeedForwardModule(d_model, ffn_expansion, dropout)
        self.mhsa = MultiHeadedSelfAttentionModule(d_model, num_heads, dropout)
        self.conv = ConvolutionModule(d_model, conv_kernel_size, dropout)
        self.ffn2 = FeedForwardModule(d_model, ffn_expansion, dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, pos_emb: Tensor, mask: Tensor | None = None) -> Tensor:
        x = x + 0.5 * self.ffn1(x)
        x = x + self.mhsa(x, pos_emb, mask)
        x = x + self.conv(x, mask)
        x = self.norm(x + 0.5 * self.ffn2(x))
        return x
