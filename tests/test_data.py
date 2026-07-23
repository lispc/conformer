"""Data pipeline tests. Skipped unless LibriSpeech train-clean-100 is present."""

from pathlib import Path

import pytest
import torch

from conformer_data.dataset import LibriSpeechDataset, collate_fn
from conformer_data.specaug import SpecAugment
from conformer_data.text import TextNormalizer, Tokenizer

ROOT = Path(__file__).resolve().parents[1]
SUBSET = ROOT / "data" / "LibriSpeech" / "train-clean-100"
TOKENIZER_MODEL = ROOT / "data" / "tokenizer" / "tokenizer.model"


def _audio_backend_available() -> bool:
    """True if torchaudio can actually read a flac from the subset."""
    if not SUBSET.is_dir():
        return False
    import torchaudio

    flacs = sorted(SUBSET.rglob("*.flac"))
    if not flacs:
        return False
    try:
        torchaudio.info(str(flacs[0]))
    except RuntimeError:
        return False
    return True


@pytest.fixture(scope="module")
def manifest(tmp_path_factory):
    if not _audio_backend_available():
        pytest.skip("LibriSpeech or a working torchaudio audio backend not present")
    from tools.prepare_data import build_manifest

    speaker = sorted(p for p in SUBSET.iterdir() if p.is_dir())[0]
    entries = build_manifest(str(speaker))
    assert entries, "no utterances found for first speaker"
    path = tmp_path_factory.mktemp("manifest") / "one_speaker.jsonl"
    import json

    with open(path, "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    return str(path), entries


def test_manifest_fields(manifest):
    _, entries = manifest
    e = entries[0]
    assert set(e) == {"id", "wav", "text", "duration"}
    assert Path(e["wav"]).exists()
    assert e["duration"] > 0
    assert e["text"] == TextNormalizer.normalize(e["text"])


def test_feature_shape(manifest):
    path, _ = manifest
    ds = LibriSpeechDataset(path, feature_config={"normalize": True})
    item = ds[0]
    assert item["features"].dim() == 2
    assert item["features"].size(1) == 80
    assert item["features"].size(0) > 0


def test_collate_padding(manifest):
    path, _ = manifest
    ds = LibriSpeechDataset(path)
    batch = collate_fn([ds[0], ds[1]])
    b = 2
    assert batch["features"].shape == (b, int(batch["lengths"].max()), 80)
    assert batch["targets"].shape[0] == b
    # collate pads U_max to at least 1 so empty targets (no tokenizer) still give a valid tensor
    assert batch["targets"].shape[1] == max(1, int(batch["target_lengths"].max()))
    assert (batch["lengths"] > 0).all()


@pytest.mark.skipif(not TOKENIZER_MODEL.exists(), reason="tokenizer not trained yet")
def test_tokenizer_roundtrip(manifest):
    path, entries = manifest
    tok = Tokenizer(str(TOKENIZER_MODEL))
    ds = LibriSpeechDataset(path, tokenizer=tok)
    item = ds[0]
    assert len(item["tokens"]) > 0
    decoded = tok.decode(item["tokens"])
    words = item["text"].replace("'", "").split()
    assert len(decoded.split()) >= max(1, len(words) - 2)  # BPE roundtrip is lossy on rare words


def test_specaug_shape_unchanged():
    specaug = SpecAugment()
    specaug.train()
    x = torch.randn(500, 80)
    y = specaug(x.clone())
    assert y.shape == x.shape
    specaug.eval()
    assert torch.equal(specaug(x.clone()), x)
