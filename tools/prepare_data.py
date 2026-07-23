"""Scan a LibriSpeech subset directory and build a manifest jsonl.

Usage:
    python tools/prepare_data.py --subset-dir data/LibriSpeech/train-clean-100 \
        --output data/manifests/train-clean-100.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformer_data.text import TextNormalizer  # noqa: E402


def build_manifest(subset_dir: str) -> list[dict]:
    """Return manifest entries {id, wav, text, duration} for one subset."""
    root = Path(subset_dir)
    entries = []
    for trans_file in sorted(root.rglob("*.trans.txt")):
        with open(trans_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                utt_id, _, text = line.partition(" ")
                wav = trans_file.parent / f"{utt_id}.flac"
                if not wav.exists():
                    continue
                info = torchaudio.info(str(wav))
                entries.append(
                    {
                        "id": utt_id,
                        "wav": str(wav),
                        "text": TextNormalizer.normalize(text),
                        "duration": info.num_frames / info.sample_rate,
                    }
                )
    entries.sort(key=lambda e: e["id"])
    return entries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    entries = build_manifest(args.subset_dir)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    hours = sum(e["duration"] for e in entries) / 3600.0
    print(f"wrote {len(entries)} utterances ({hours:.2f} h) to {out}")


if __name__ == "__main__":
    main()
