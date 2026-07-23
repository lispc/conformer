"""LibriSpeech dataset, collate function, and dynamic (bucketing) batch sampler."""

import json
import random
from pathlib import Path
from typing import Iterator

import torch
import torchaudio
from torch import Tensor
from torch.utils.data import Dataset, Sampler

from .features import extract_features
from .specaug import SpecAugment
from .text import TextNormalizer, Tokenizer


class LibriSpeechDataset(Dataset):
    """Dataset over a manifest jsonl file (fields: id, wav, text, duration).

    Features are extracted lazily in __getitem__. Returns a dict with keys:
    id, text, features [T, 80], tokens (list[int]), num_frames.
    """

    def __init__(
        self,
        manifest_path: str,
        tokenizer: Tokenizer | None = None,
        feature_config: dict | None = None,
        specaug: SpecAugment | None = None,
        sample_rate: int = 16000,
    ):
        self.entries = []
        with open(manifest_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.entries.append(json.loads(line))
        self.tokenizer = tokenizer
        self.feature_config = feature_config or {}
        self.specaug = specaug
        self.sample_rate = sample_rate

    def __len__(self) -> int:
        return len(self.entries)

    def frame_count(self, index: int) -> int:
        """Approximate feature-frame count from the manifest duration (10ms hop)."""
        return int(self.entries[index]["duration"] * 100.0) + 1

    def __getitem__(self, index: int) -> dict:
        e = self.entries[index]
        waveform, sr = torchaudio.load(e["wav"])
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
        feats = extract_features(waveform, self.sample_rate, **self.feature_config)
        if self.specaug is not None:
            feats = self.specaug(feats)
        text = TextNormalizer.normalize(e["text"])
        tokens = self.tokenizer.encode(text) if self.tokenizer is not None else []
        return {
            "id": e["id"],
            "text": text,
            "features": feats,
            "tokens": tokens,
            "num_frames": feats.size(0),
        }


def collate_fn(batch: list[dict]) -> dict:
    """Pad features to [B, T_max, 80] and targets to [B, U_max]."""
    b = len(batch)
    t_max = max(item["features"].size(0) for item in batch)
    f_dim = batch[0]["features"].size(1)
    u_max = max(1, max(len(item["tokens"]) for item in batch))

    features = torch.zeros(b, t_max, f_dim)
    lengths = torch.zeros(b, dtype=torch.long)
    targets = torch.zeros(b, u_max, dtype=torch.long)
    target_lengths = torch.zeros(b, dtype=torch.long)

    for i, item in enumerate(batch):
        t = item["features"].size(0)
        features[i, :t] = item["features"]
        lengths[i] = t
        u = len(item["tokens"])
        if u > 0:
            targets[i, :u] = torch.tensor(item["tokens"], dtype=torch.long)
        target_lengths[i] = u

    return {
        "ids": [item["id"] for item in batch],
        "texts": [item["text"] for item in batch],
        "features": features,
        "lengths": lengths,
        "targets": targets,
        "target_lengths": target_lengths,
    }


class DynamicBatchSampler(Sampler[list[int]]):
    """Yield batches of indices whose padded frame count stays under max_frames.

    Indices are shuffled, grouped into buckets sorted by length (to reduce
    padding), packed into batches limited by ``max_frames`` (approximated as
    batch_size * longest_utterance_in_batch), and the batch order is shuffled.
    """

    def __init__(
        self,
        dataset: LibriSpeechDataset,
        max_frames: int = 16000,
        shuffle: bool = True,
        seed: int = 42,
        num_buckets: int = 100,
    ):
        self.lengths = [dataset.frame_count(i) for i in range(len(dataset))]
        self.max_frames = max_frames
        self.shuffle = shuffle
        self.seed = seed
        # cap bucket count so buckets stay meaningfully large even on tiny datasets
        effective_buckets = max(1, min(num_buckets, len(dataset) // 50))
        self.bucket_size = max(1, -(-len(dataset) // effective_buckets))
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _build_batches(self) -> list[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(indices)
        batches: list[list[int]] = []
        for i in range(0, len(indices), self.bucket_size):
            bucket = sorted(indices[i : i + self.bucket_size], key=lambda j: self.lengths[j])
            batch: list[int] = []
            for idx in bucket:
                longest = max(self.lengths[idx], self.lengths[batch[-1]] if batch else 0)
                if batch and longest * (len(batch) + 1) > self.max_frames:
                    batches.append(batch)
                    batch = []
                batch.append(idx)
            if batch:
                batches.append(batch)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._build_batches())

    def __len__(self) -> int:
        total = sum(self.lengths)
        return max(1, (total + self.max_frames - 1) // self.max_frames)
