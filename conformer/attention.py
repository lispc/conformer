"""Multi-head self-attention with Transformer-XL relative positional encoding."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class RelPositionalEncoding:
    """Sinusoidal relative position encodings, generated per length and cached.

    Returns a tensor [1, 2T - 1, d_model] whose index i corresponds to the
    relative position (T - 1 - i), i.e. positions T-1 ... 0 ... -(T-1).
    """

    def __init__(self, d_model: int):
        self.d_model = d_model
        self._cache: dict[tuple[int, torch.device, torch.dtype], Tensor] = {}

    def __call__(self, length: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        key = (length, device, dtype)
        if key not in self._cache:
            self._cache[key] = self._make(length, device, dtype)
        return self._cache[key]

    def _make(self, length: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        position = torch.arange(0, length, dtype=torch.float32, device=device).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, dtype=torch.float32, device=device)
            * -(math.log(10000.0) / self.d_model)
        )
        pe_pos = torch.zeros(length, self.d_model, device=device)
        pe_neg = torch.zeros(length, self.d_model, device=device)
        pe_pos[:, 0::2] = torch.sin(position * div_term)
        pe_pos[:, 1::2] = torch.cos(position * div_term)
        pe_neg[:, 0::2] = torch.sin(-position * div_term)
        pe_neg[:, 1::2] = torch.cos(-position * div_term)
        # Positive part reversed: positions length-1 ... 0; negative part: -1 ... -(length-1)
        pe = torch.cat([pe_pos.flip(0), pe_neg[1:]], dim=0).unsqueeze(0)
        return pe.to(dtype)


class RelPositionMultiHeadedAttention(nn.Module):
    """Transformer-XL style relative multi-head self-attention."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.linear_q = nn.Linear(d_model, d_model)
        self.linear_k = nn.Linear(d_model, d_model)
        self.linear_v = nn.Linear(d_model, d_model)
        self.linear_out = nn.Linear(d_model, d_model)
        self.linear_pos = nn.Linear(d_model, d_model, bias=False)

        self.pos_bias_u = nn.Parameter(torch.zeros(num_heads, self.head_dim))
        self.pos_bias_v = nn.Parameter(torch.zeros(num_heads, self.head_dim))

        self.dropout = nn.Dropout(dropout)

    def _rel_shift(self, x: Tensor) -> Tensor:
        """Align the [B, H, T, 2T-1] position scores to [B, H, T, T].

        After the shift, entry [.., i, j] scores query i against relative
        position (j - i).
        """
        b, h, t, _ = x.shape
        zero_pad = x.new_zeros(b, h, t, 1)
        x_padded = torch.cat([zero_pad, x], dim=-1)  # [B, H, T, 2T]
        x_padded = x_padded.view(b, h, 2 * t, t)
        x = x_padded[:, :, 1:].view(b, h, t, 2 * t - 1)
        return x[..., :t]

    def forward(self, x: Tensor, pos_emb: Tensor, mask: Tensor | None = None) -> Tensor:
        """
        Args:
            x: [B, T, d_model]
            pos_emb: [1, 2T - 1, d_model] from RelPositionalEncoding
            mask: [B, T] bool, True for valid (non-padded) positions
        """
        b, t, _ = x.shape
        h, d = self.num_heads, self.head_dim

        q = self.linear_q(x).view(b, t, h, d)
        k = self.linear_k(x).view(b, t, h, d).transpose(1, 2)  # [B, H, T, d]
        v = self.linear_v(x).view(b, t, h, d).transpose(1, 2)  # [B, H, T, d]
        p = self.linear_pos(pos_emb).view(-1, h, d)  # [2T-1, H, d]

        q_u = (q + self.pos_bias_u).transpose(1, 2)  # [B, H, T, d]
        q_v = (q + self.pos_bias_v).transpose(1, 2)  # [B, H, T, d]

        ac = q_u @ k.transpose(-2, -1)  # [B, H, T, T]
        bd = q_v @ p.permute(1, 2, 0).unsqueeze(0)  # [B, H, T, 2T-1]
        bd = self._rel_shift(bd)  # [B, H, T, T]

        scores = (ac + bd) / math.sqrt(d)
        if mask is not None:
            scores = scores.masked_fill(~mask.view(b, 1, 1, t), float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).reshape(b, t, self.d_model)
        return self.linear_out(out)


class MultiHeadedSelfAttentionModule(nn.Module):
    """LayerNorm -> RelPositionMultiHeadedAttention -> Dropout."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.attn = RelPositionMultiHeadedAttention(d_model, num_heads, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, pos_emb: Tensor, mask: Tensor | None = None) -> Tensor:
        return self.dropout(self.attn(self.norm(x), pos_emb, mask))
