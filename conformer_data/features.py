"""Log-mel filterbank feature extraction (Kaldi-compatible)."""

import torch
from torch import Tensor
from torchaudio.compliance import kaldi


def extract_features(
    waveform: Tensor,
    sample_rate: int,
    num_mel_bins: int = 80,
    frame_length_ms: float = 25.0,
    frame_shift_ms: float = 10.0,
    normalize: bool = True,
) -> Tensor:
    """Extract 80-dim log-mel filterbank features.

    Args:
        waveform: [channels, samples] float tensor (mono is mixed down)
        sample_rate: waveform sample rate
        normalize: per-utterance mean-variance normalization
    Returns:
        features [T, num_mel_bins]
    """
    if waveform.dim() == 2 and waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    feats = kaldi.fbank(
        waveform,
        num_mel_bins=num_mel_bins,
        frame_length=frame_length_ms,
        frame_shift=frame_shift_ms,
        sample_frequency=float(sample_rate),
        dither=0.0,
    )
    if normalize:
        feats = (feats - feats.mean()) / (feats.std() + 1e-5)
    return feats
