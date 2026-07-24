"""Greedy RNN-T decoding + WER evaluation.

Usage:
    python decode.py --config configs/conformer_s_100h.yaml \
        --checkpoint checkpoints/conformer_s_100h/ckpt_epoch120.pt \
        --manifest data/manifests/test-clean.jsonl \
        --output hypotheses/test-clean.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

import jiwer
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conformer.model import ConformerTransducer  # noqa: E402
from conformer_data.dataset import LibriSpeechDataset  # noqa: E402
from conformer_data.text import Tokenizer  # noqa: E402
from lm.model import LSTMLanguageModel  # noqa: E402


def load_model(config: dict, checkpoint: str, device: torch.device) -> ConformerTransducer:
    """Build a ConformerTransducer from config and load checkpoint weights."""
    model = ConformerTransducer(config["model"])
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state)
    return model.to(device).eval()


def load_lm(checkpoint: str, vocab_size: int, device: torch.device) -> LSTMLanguageModel:
    """Load a trained LSTM LM checkpoint for shallow fusion."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = LSTMLanguageModel(
        ckpt.get("vocab_size", vocab_size),
        hidden=ckpt.get("hidden", 4096),
        num_layers=ckpt.get("num_layers", 3),
    )
    state = ckpt["model"] if "model" in ckpt else ckpt
    state = {k.removeprefix("module."): v for k, v in state.items()}
    # older checkpoints carry an unused proj.weight from before the tied model
    # stopped registering proj; drop it
    if model.tie_weights:
        state = {k: v for k, v in state.items() if not k.startswith("proj.")}
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def evaluate_wer(
    model: ConformerTransducer,
    manifest_path: str,
    tokenizer: Tokenizer,
    device: torch.device,
    feature_config: dict | None = None,
    sample_rate: int = 16000,
    max_utterances: int | None = None,
    max_symbols_per_step: int = 10,
    beam_size: int = 1,
    lm: LSTMLanguageModel | None = None,
    lm_weight: float = 0.0,
) -> tuple[float, list[dict]]:
    """Decode a manifest and return (corpus WER, per-utterance records).

    beam_size == 1 uses greedy decoding; beam_size > 1 uses beam search
    (with LM shallow fusion when ``lm`` and ``lm_weight > 0`` are given).
    """
    dataset = LibriSpeechDataset(
        manifest_path,
        tokenizer=tokenizer,
        feature_config=feature_config,
        specaug=None,
        sample_rate=sample_rate,
    )
    n = len(dataset) if max_utterances is None else min(len(dataset), max_utterances)
    refs, hyps, records = [], [], []
    model.eval()
    for i in range(n):
        item = dataset[i]
        features = item["features"].unsqueeze(0).to(device)
        lengths = torch.tensor([item["num_frames"]], device=device)
        if beam_size > 1:
            ids = model.beam_search_decode(
                features, lengths, beam_size, lm=lm, lm_weight=lm_weight
            )[0]
        else:
            ids = model.greedy_decode(features, lengths, max_symbols_per_step)[0]
        hyp = tokenizer.decode(ids)
        refs.append(item["text"])
        hyps.append(hyp)
        records.append({"id": item["id"], "text": item["text"], "hypothesis": hyp})
    wer = jiwer.wer(refs, hyps) if refs else 0.0
    return wer, records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", default=None, help="hypotheses jsonl path")
    parser.add_argument("--max-utterances", type=int, default=None)
    parser.add_argument("--beam-size", type=int, default=1,
                        help="1 = greedy (default), >1 = RNN-T beam search")
    parser.add_argument("--lm-checkpoint", default=None,
                        help="LSTM LM checkpoint for shallow fusion (beam search only)")
    parser.add_argument("--lm-weight", type=float, default=0.0,
                        help="shallow fusion weight lambda (0 = LM unused)")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer(config["data"]["tokenizer"])
    model = load_model(config, args.checkpoint, device)
    lm = None
    if args.lm_checkpoint and args.lm_weight > 0.0:
        lm = load_lm(args.lm_checkpoint, tokenizer.vocab_size, device)

    wer, records = evaluate_wer(
        model,
        args.manifest,
        tokenizer,
        device,
        feature_config=config["features"],
        sample_rate=config["data"]["sample_rate"],
        max_utterances=args.max_utterances,
        max_symbols_per_step=config["decoding"]["max_symbols_per_step"],
        beam_size=args.beam_size,
        lm=lm,
        lm_weight=args.lm_weight,
    )

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {len(records)} hypotheses to {out}")
    print(f"WER: {wer * 100:.2f}%  ({len(records)} utterances)")


if __name__ == "__main__":
    main()
