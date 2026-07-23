"""Training entry point for the Conformer Transducer.

Single GPU:
    python train.py --config configs/conformer_s_100h.yaml
DDP:
    torchrun --nproc_per_node=N train.py --config configs/conformer_s_100h.yaml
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
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conformer.loss import rnnt_loss  # noqa: E402
from conformer.model import ConformerTransducer  # noqa: E402
from conformer_data.dataset import (  # noqa: E402
    DynamicBatchSampler,
    LibriSpeechDataset,
    collate_fn,
)
from conformer_data.specaug import SpecAugment  # noqa: E402
from conformer_data.text import Tokenizer  # noqa: E402
from decode import evaluate_wer  # noqa: E402


def setup_distributed() -> tuple[int, int, int]:
    """Return (rank, world_size, local_rank); initializes DDP when launched via torchrun."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if world_size > 1:
            backend = "nccl" if torch.cuda.is_available() else "gloo"
            dist.init_process_group(backend)
        return rank, world_size, local_rank
    return 0, 1, 0


def lr_lambda_factory(peak_lr: float, warmup_steps: int):
    def lr_lambda(step: int) -> float:
        # Noam decay normalized so lr == peak_lr at step == warmup_steps;
        # LambdaLR multiplies this by the optimizer's base lr (peak_lr).
        step = max(step, 1)
        return warmup_steps**0.5 * min(step**-0.5, step * warmup_steps**-1.5)

    return lr_lambda


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    step: int,
    config: dict,
) -> None:
    raw = model.module if isinstance(model, DDP) else model
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": raw.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "step": step,
            "config": config,
        },
        path,
    )


def prune_checkpoints(ckpt_dir: Path, keep: int) -> None:
    ckpts = sorted(ckpt_dir.glob("ckpt_*.pt"), key=lambda p: p.stat().st_mtime)
    for old in ckpts[:-keep]:
        old.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None, help="checkpoint path to resume from")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    tcfg = config["training"]

    rank, world_size, local_rank = setup_distributed()
    is_main = rank == 0

    seed = tcfg["seed"] + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device(
        f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    )
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    tokenizer = Tokenizer(config["data"]["tokenizer"])
    config["model"]["vocab_size"] = tokenizer.vocab_size

    model = ConformerTransducer(config["model"]).to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
    raw_model = model.module if isinstance(model, DDP) else model
    if is_main:
        print(f"model parameters: {raw_model.count_parameters():,}")

    d_model = config["model"]["d_model"]
    peak_lr = tcfg["peak_lr"] or 0.05 / math.sqrt(d_model)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=peak_lr,
        betas=tuple(tcfg["betas"]),
        eps=tcfg["eps"],
        weight_decay=tcfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda_factory(peak_lr, tcfg["warmup_steps"])
    )

    specaug = SpecAugment(**config["specaug"])
    train_set = LibriSpeechDataset(
        config["data"]["train_manifest"],
        tokenizer=tokenizer,
        feature_config=config["features"],
        specaug=specaug,
        sample_rate=config["data"]["sample_rate"],
    )
    sampler = DynamicBatchSampler(
        train_set, max_frames=tcfg["max_frames_per_batch"], seed=tcfg["seed"]
    )

    start_epoch, global_step = 0, 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"]
        global_step = ckpt["step"]
        if is_main:
            print(f"resumed from {args.resume} (epoch {start_epoch}, step {global_step})")

    writer = SummaryWriter(config["training"]["log_dir"]) if is_main else None
    ckpt_dir = Path(tcfg["checkpoint_dir"])

    for epoch in range(start_epoch, tcfg["epochs"]):
        model.train()
        sampler.set_epoch(epoch)
        batches = list(sampler)[rank::world_size]  # partition batches across ranks
        loader = DataLoader(
            train_set,
            batch_sampler=batches,
            collate_fn=collate_fn,
            num_workers=tcfg["num_workers"],
            pin_memory=torch.cuda.is_available(),
        )

        epoch_loss, epoch_steps, t0 = 0.0, 0, time.time()
        for batch_idx, batch in enumerate(loader):
            features = batch["features"].to(device, non_blocking=True)
            lengths = batch["lengths"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(device, non_blocking=True)

            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=tcfg["bf16"]
            ):
                logits, out_lengths = model(features, lengths, targets, target_lengths)
            loss = rnnt_loss(
                logits,
                targets,
                out_lengths,
                target_lengths,
                blank=raw_model.blank_id,
                use_builtin=tcfg["use_builtin_loss"],
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            optimizer.step()
            scheduler.step()
            global_step += 1
            epoch_loss += loss.item()
            epoch_steps += 1

            if is_main and global_step % tcfg["log_every"] == 0:
                avg = epoch_loss / epoch_steps
                lr = scheduler.get_last_lr()[0]
                elapsed = time.time() - t0
                steps_left = len(loader) - batch_idx - 1
                eta = elapsed / (batch_idx + 1) * steps_left
                print(
                    f"epoch {epoch} step {global_step} "
                    f"({batch_idx + 1}/{len(loader)}) loss {avg:.4f} lr {lr:.2e} "
                    f"epoch ETA {eta / 60:.1f} min"
                )
                writer.add_scalar("train/loss", avg, global_step)
                writer.add_scalar("train/lr", lr, global_step)
                epoch_loss, epoch_steps = 0.0, 0

            if is_main and global_step % tcfg["save_every"] == 0:
                save_checkpoint(
                    ckpt_dir / f"ckpt_step{global_step}.pt",
                    model, optimizer, scheduler, epoch, global_step, config,
                )
                prune_checkpoints(ckpt_dir, tcfg["keep_checkpoints"])

        if is_main:
            save_checkpoint(
                ckpt_dir / f"ckpt_epoch{epoch + 1}.pt",
                model, optimizer, scheduler, epoch + 1, global_step, config,
            )
            prune_checkpoints(ckpt_dir, tcfg["keep_checkpoints"])
            writer.add_scalar("train/epoch", epoch + 1, global_step)

            if (epoch + 1) % tcfg["eval_every"] == 0:
                wer, _ = evaluate_wer(
                    raw_model,
                    config["data"]["dev_manifest"],
                    tokenizer,
                    device,
                    feature_config=config["features"],
                    sample_rate=config["data"]["sample_rate"],
                    max_utterances=tcfg["eval_max_utterances"],
                    max_symbols_per_step=config["decoding"]["max_symbols_per_step"],
                )
                print(f"epoch {epoch + 1}: dev-clean WER {wer * 100:.2f}%")
                writer.add_scalar("eval/wer", wer, global_step)
                model.train()

    if is_main and writer is not None:
        writer.close()
    if world_size > 1:
        # keep non-zero ranks from tearing down the process group while
        # rank 0 is still running its end-of-epoch eval
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
