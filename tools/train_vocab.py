"""Train a sentencepiece BPE vocab from manifest transcripts.

Usage:
    python tools/train_vocab.py --manifest data/manifests/train-clean-100.jsonl \
        --output-dir data/tokenizer --vocab-size 1000
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import sentencepiece as spm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, nargs="+")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--vocab-size", type=int, default=1000)
    parser.add_argument("--model-type", default="bpe")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tmp:
        for manifest in args.manifest:
            with open(manifest) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        tmp.write(json.loads(line)["text"] + "\n")
        corpus = tmp.name

    spm.SentencePieceTrainer.train(
        input=corpus,
        model_prefix=str(out_dir / "tokenizer"),
        vocab_size=args.vocab_size,
        model_type=args.model_type,
        character_coverage=1.0,
        bos_id=-1,
        eos_id=-1,
    )
    print(f"saved {out_dir / 'tokenizer.model'} and {out_dir / 'tokenizer.vocab'}")


if __name__ == "__main__":
    main()
