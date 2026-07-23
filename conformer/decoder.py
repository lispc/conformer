"""RNN-T prediction network (decoder): embedding + single-layer LSTM."""

import torch
import torch.nn as nn
from torch import Tensor


class RNNDecoder(nn.Module):
    """Prediction network for the transducer.

    The embedding table has vocab_size + 1 rows; index ``vocab_size`` is the
    SOS symbol prepended to targets during training and used as the initial
    symbol for greedy decoding. It coincides with the joint network's blank id.
    """

    def __init__(self, vocab_size: int, dim: int = 320):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.sos_id = vocab_size
        self.embedding = nn.Embedding(vocab_size + 1, dim)
        self.lstm = nn.LSTM(dim, dim, num_layers=1, batch_first=True)

    def forward(
        self,
        tokens: Tensor,
        state: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Batched forward over a full sequence.

        Args:
            tokens: [B, U] token ids
            state: optional (h, c) each [1, B, dim]
        Returns:
            outputs [B, U, dim], new state
        """
        out, state = self.lstm(self.embedding(tokens), state)
        return out, state

    def step(
        self,
        token: Tensor,
        state: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Single decoding step.

        Args:
            token: [B] previous token ids
            state: optional (h, c)
        Returns:
            output [B, dim], new state
        """
        out, state = self.lstm(self.embedding(token).unsqueeze(1), state)
        return out.squeeze(1), state
