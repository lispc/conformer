"""SpecAugment (LibriSpeech basic policy adapted to the Conformer paper)."""

import random

import torch.nn as nn
from torch import Tensor


class SpecAugment(nn.Module):
    """2 frequency masks (width 27) and up to 10 time masks whose width is at
    most 5% of the utterance length each; masked values set to 0.

    Operates on a single utterance [T, F]. No-op when ``enabled`` is False.
    """

    def __init__(
        self,
        num_freq_masks: int = 2,
        freq_mask_width: int = 27,
        num_time_masks: int = 10,
        time_mask_ratio: float = 0.05,
        enabled: bool = True,
    ):
        super().__init__()
        self.num_freq_masks = num_freq_masks
        self.freq_mask_width = freq_mask_width
        self.num_time_masks = num_time_masks
        self.time_mask_ratio = time_mask_ratio
        self.enabled = enabled

    def forward(self, x: Tensor) -> Tensor:
        if not self.enabled or not self.training:
            return x
        t, f = x.shape
        for _ in range(self.num_freq_masks):
            w = random.randint(0, min(self.freq_mask_width, f))
            if w > 0:
                f0 = random.randint(0, f - w)
                x[:, f0 : f0 + w] = 0.0
        max_w = max(1, int(self.time_mask_ratio * t))
        for _ in range(self.num_time_masks):
            w = random.randint(0, max_w)
            if w > 0 and t - w > 0:
                t0 = random.randint(0, t - w)
                x[t0 : t0 + w, :] = 0.0
        return x
