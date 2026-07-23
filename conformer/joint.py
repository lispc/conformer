"""RNN-T joint network."""

import torch
import torch.nn as nn
from torch import Tensor


class JointNetwork(nn.Module):
    """joint(f, g) = Linear(tanh(enc_proj(f) + dec_proj(g))) -> logits over vocab+1.

    The last output index (vocab_size) is the blank symbol.
    """

    def __init__(self, d_model: int, dec_dim: int, joint_dim: int, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.enc_proj = nn.Linear(d_model, joint_dim)
        self.dec_proj = nn.Linear(dec_dim, joint_dim)
        self.out = nn.Linear(joint_dim, vocab_size + 1)

    def forward(self, enc: Tensor, dec: Tensor) -> Tensor:
        """Full grid for training.

        Args:
            enc: [B, T, d_model]
            dec: [B, U, dec_dim]
        Returns:
            logits [B, T, U, vocab_size + 1]
        """
        e = self.enc_proj(enc).unsqueeze(2)  # [B, T, 1, J]
        d = self.dec_proj(dec).unsqueeze(1)  # [B, 1, U, J]
        return self.out(torch.tanh(e + d))

    def step(self, enc_t: Tensor, dec_u: Tensor) -> Tensor:
        """Single step for greedy decoding.

        Args:
            enc_t: [B, d_model] encoder output at one frame
            dec_u: [B, dec_dim] decoder output at one step
        Returns:
            logits [B, vocab_size + 1]
        """
        return self.out(torch.tanh(self.enc_proj(enc_t) + self.dec_proj(dec_u)))
