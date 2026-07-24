"""LSTM language model over the acoustic model's subword vocab."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class LSTMLanguageModel(nn.Module):
    """Embedding + multi-layer LSTM + output projection (paper: 3 x 4096).

    The input embedding table has ``vocab_size + 1`` rows; index
    ``vocab_size`` is the BOS context symbol (never predicted). With
    ``tie_weights=True`` the output projection shares the embedding weights
    (sliced to the predictable rows), which requires ``emb_dim == hidden``.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden: int = 4096,
        num_layers: int = 3,
        emb_dim: int | None = None,
        dropout: float = 0.1,
        tie_weights: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.bos_id = vocab_size
        self.hidden = hidden
        self.num_layers = num_layers
        self.tie_weights = tie_weights
        if tie_weights:
            emb_dim = hidden
        elif emb_dim is None:
            emb_dim = hidden
        self.embedding = nn.Embedding(vocab_size + 1, emb_dim)
        self.lstm = nn.LSTM(
            emb_dim,
            hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # Only register the output projection when not tying weights;
        # an unused parameter breaks DDP (no gradient in backward).
        if tie_weights:
            assert emb_dim == hidden
            self.proj = None
        else:
            self.proj = nn.Linear(hidden, vocab_size, bias=False)

    def _logits(self, out: Tensor) -> Tensor:
        if self.tie_weights:
            return F.linear(out, self.embedding.weight[: self.vocab_size])
        return self.proj(out)

    def forward(self, tokens: Tensor) -> Tensor:
        """tokens [B, T] -> logits [B, T, vocab_size]."""
        out, _ = self.lstm(self.embedding(tokens))
        return self._logits(out)

    def step(
        self,
        token: Tensor,
        state: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Single decoding step for shallow fusion.

        Args:
            token: [B] previous token ids (bos_id for sentence start)
            state: optional (h, c)
        Returns:
            log_probs [B, vocab_size], new state
        """
        out, state = self.lstm(self.embedding(token).unsqueeze(1), state)
        log_probs = F.log_softmax(self._logits(out.squeeze(1)).float(), dim=-1)
        return log_probs, state

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
