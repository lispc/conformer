"""Train the external LSTM language model for shallow fusion.

Single GPU:
    python train_lm.py --corpus data/lm_corpus.txt --dev data/lm_dev.txt \
        --tokenizer data/tokenizer_960/tokenizer.model
DDP:
    torchrun --nproc_per_node=N train_lm.py ...
"""

import argparse
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conformer_data.text import Tokenizer  # noqa: E402
from lm.model import LSTMLanguageModel  # noqa: E402


def setup_distributed() -> tuple[int, int, int]:
    """Return (rank, world_size, local_rank); initializes DDP under torchrun."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if world_size > 1:
            dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        return rank, world_size, local_rank
    return 0, 1, 0


def stream_id_batches(
    path: str,
    tokenizer: Tokenizer,
    bos_id: int,
    seq_len: int,
    batch_size: int,
    max_lines: int | None = None,
):
    """Stream the corpus line by line, yielding (inputs, targets) tensors.

    Lines are normalized + tokenized on the fly and concatenated into a
    continuous id stream (BOS inserted at each sentence start), then cut into
    non-overlapping fixed-length chunks of seq_len + 1 ids. Inputs are the
    first seq_len ids, targets the last seq_len; BOS positions in the targets
    are set to -100 (ignored by the loss) since BOS is context-only.
    Never holds the corpus in memory.
    """
    buf_ids: list[int] = []
    buf_bos: list[bool] = []  # True where the id is a BOS marker
    batch: list[tuple[list[int], list[int]]] = []
    with open(path) as f:
        for i, line in enumerate(f):
            if max_lines is not None and i >= max_lines:
                break
            line = line.strip()
            if not line:
                continue
            ids = tokenizer.encode(line)
            if not ids:
                continue
            buf_ids.append(bos_id)
            buf_bos.append(True)
            buf_ids.extend(ids)
            buf_bos.extend([False] * len(ids))
            while len(buf_ids) >= seq_len + 1:
                chunk = buf_ids[: seq_len + 1]
                bos = buf_bos[: seq_len + 1]
                buf_ids = buf_ids[seq_len:]
                buf_bos = buf_bos[seq_len:]
                inputs = chunk[:-1]
                targets = [-100 if b else t for t, b in zip(chunk[1:], bos[1:])]
                batch.append((inputs, targets))
                if len(batch) == batch_size:
                    yield (
                        torch.tensor([b[0] for b in batch], dtype=torch.long),
                        torch.tensor([b[1] for b in batch], dtype=torch.long),
                    )
                    batch = []


@torch.no_grad()
def evaluate_ppl(
    model: LSTMLanguageModel,
    dev_path: str,
    tokenizer: Tokenizer,
    device: torch.device,
    max_lines: int | None = None,
) -> tuple[float, float]:
    """Return (token-level PPL, word-level PPL) on a heldout text file."""
    model.eval()
    total_loss, total_tokens, total_words = 0.0, 0, 0
    with open(dev_path) as f:
        for i, line in enumerate(f):
            if max_lines is not None and i >= max_lines:
                break
            ids = tokenizer.encode(line.strip())
            if not ids:
                continue
            seq = torch.tensor([[model.bos_id] + ids], dtype=torch.long, device=device)
            logits = model(seq[:, :-1])
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), seq[:, 1:].reshape(-1)
            )
            total_loss += loss.item() * len(ids)
            total_tokens += len(ids)
            total_words += len(line.split())
    if total_tokens == 0:
        return float("inf"), float("inf")
    mean_nll = total_loss / total_tokens
    return math.exp(mean_nll), math.exp(mean_nll * total_tokens / max(total_words, 1))


def save_checkpoint(path: Path, model, optimizer, epoch: int, step: int, args) -> None:
    raw = model.module if isinstance(model, DDP) else model
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": raw.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "step": step,
            "vocab_size": raw.vocab_size,
            "hidden": raw.hidden,
            "num_layers": raw.num_layers,
            "args": vars(args),
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--dev", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output-dir", default="checkpoints/lm_lstm")
    parser.add_argument("--log-dir", default="runs/lm_lstm")
    parser.add_argument("--max-lines", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    rank, world_size, local_rank = setup_distributed()
    is_main = rank == 0

    seed = args.seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    tokenizer = Tokenizer(args.tokenizer)
    model = LSTMLanguageModel(
        tokenizer.vocab_size,
        hidden=args.hidden,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
    raw_model = model.module if isinstance(model, DDP) else model
    if is_main:
        print(f"LM parameters: {raw_model.count_parameters():,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    start_epoch, global_step = 0, 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"]
        global_step = ckpt["step"]
        if is_main:
            print(f"resumed from {args.resume} (epoch {start_epoch}, step {global_step})")

    writer = SummaryWriter(args.log_dir) if is_main else None
    out_dir = Path(args.output_dir)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        batches = stream_id_batches(
            args.corpus, tokenizer, raw_model.bos_id,
            args.seq_len, args.batch_size, args.max_lines,
        )
        run_loss, run_tokens, run_steps, t0 = 0.0, 0, 0, time.time()
        for batch_idx, (inputs, targets) in enumerate(batches):
            if batch_idx % world_size != rank:
                continue
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                logits = model(inputs)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            global_step += 1
            n_tok = int((targets != -100).sum())
            run_loss += loss.item() * n_tok
            run_tokens += n_tok
            run_steps += 1

            if is_main and global_step % args.log_every == 0:
                nll = run_loss / max(run_tokens, 1)
                print(
                    f"epoch {epoch} step {global_step} loss {nll:.4f} "
                    f"token PPL {math.exp(min(nll, 20)):.1f} "
                    f"({run_steps / (time.time() - t0):.1f} it/s)",
                    flush=True,
                )
                writer.add_scalar("train/loss", nll, global_step)
                writer.add_scalar("train/token_ppl", math.exp(min(nll, 20)), global_step)
                run_loss, run_tokens, run_steps, t0 = 0.0, 0, 0, time.time()

            if is_main and global_step % args.eval_every == 0:
                tok_ppl, word_ppl = evaluate_ppl(
                    raw_model, args.dev, tokenizer, device
                )
                print(f"step {global_step}: dev token PPL {tok_ppl:.2f} "
                      f"word PPL {word_ppl:.2f}", flush=True)
                writer.add_scalar("eval/token_ppl", tok_ppl, global_step)
                writer.add_scalar("eval/word_ppl", word_ppl, global_step)
                model.train()

            if is_main and global_step % args.save_every == 0:
                save_checkpoint(out_dir / f"ckpt_step{global_step}.pt",
                                model, optimizer, epoch, global_step, args)

        if is_main:
            save_checkpoint(out_dir / f"ckpt_epoch{epoch + 1}.pt",
                            model, optimizer, epoch + 1, global_step, args)

    if is_main:
        tok_ppl, word_ppl = evaluate_ppl(raw_model, args.dev, tokenizer, device)
        print(f"final: dev token PPL {tok_ppl:.2f} word PPL {word_ppl:.2f}")
        if writer is not None:
            writer.close()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
