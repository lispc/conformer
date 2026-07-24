"""Build LM training / heldout text files.

Merges the (normalized) LibriSpeech 800M-word LM corpus with the 960h
transcripts into data/lm_corpus.txt, and writes dev-clean + dev-other
transcripts to data/lm_dev.txt for PPL evaluation.

Usage:
    python tools/prepare_lm_data.py \
        --lm-corpus data/librispeech-lm-norm.txt \
        --train-manifest manifests/train-960.jsonl \
        --dev-manifests manifests/dev-clean.jsonl manifests/dev-other.jsonl \
        --output data/lm_corpus.txt --dev-output data/lm_dev.txt
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformer_data.text import TextNormalizer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm-corpus", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--dev-manifests", required=True, nargs="+")
    parser.add_argument("--output", required=True)
    parser.add_argument("--dev-output", required=True)
    parser.add_argument("--max-lines", type=int, default=None,
                        help="cap lines read from the big LM corpus")
    args = parser.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_lines = 0
    with open(args.lm_corpus) as f, open(out, "w") as g:
        for i, line in enumerate(f):
            if args.max_lines is not None and i >= args.max_lines:
                break
            text = TextNormalizer.normalize(line)
            if text:
                g.write(text + "\n")
                n_lines += 1
            if (i + 1) % 1_000_000 == 0:
                print(f"processed {i + 1:,} corpus lines", flush=True)
    with open(args.train_manifest) as f, open(out, "a") as g:
        n_train = 0
        for line in f:
            line = line.strip()
            if not line:
                continue
            text = TextNormalizer.normalize(json.loads(line)["text"])
            if text:
                g.write(text + "\n")
                n_train += 1
    print(f"wrote {n_lines:,} corpus lines + {n_train:,} transcript lines to {out}")

    dev_out = Path(args.dev_output)
    n_dev = 0
    with open(dev_out, "w") as g:
        for manifest in args.dev_manifests:
            with open(manifest) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    text = TextNormalizer.normalize(json.loads(line)["text"])
                    if text:
                        g.write(text + "\n")
                        n_dev += 1
    print(f"wrote {n_dev:,} dev lines to {dev_out}")


if __name__ == "__main__":
    main()
