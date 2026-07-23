"""RNN-T loss: pure-PyTorch forward algorithm + torchaudio builtin wrapper."""

import torch
import torch.nn.functional as F
from torch import Tensor


def rnnt_loss_custom(
    logits: Tensor,
    targets: Tensor,
    logit_lengths: Tensor,
    target_lengths: Tensor,
    blank: int = -1,
    reduction: str = "mean",
) -> Tensor:
    """Differentiable RNN-T loss via the forward (alpha) recursion.

    Args:
        logits: [B, T, U + 1, V + 1] raw joint-network logits (blank included)
        targets: [B, U] token ids (padding values are ignored via lengths)
        logit_lengths: [B] valid encoder-frame counts (<= T)
        target_lengths: [B] valid target counts (<= U)
        blank: blank index in the last dimension (-1 = last)
        reduction: "mean" | "sum" | "none" ("mean" matches torchaudio: mean of
            per-sample negative log-likelihoods over the batch)

    The recursion (0-based frames):
        alpha[0, 0] = 0
        alpha[t, u] = logaddexp(alpha[t-1, u] + blank_lp[t-1, u],
                                alpha[t, u-1] + token_lp[t, u-1])
        loss = -(alpha[T_b - 1, U_b] + blank_lp[T_b - 1, U_b])
    Positions beyond each utterance's valid length are never read by the
    recursion, so no explicit length masking is needed inside the loops.
    """
    log_probs = F.log_softmax(logits.float(), dim=-1)
    b, t_max, u_max1, vocab1 = log_probs.shape
    u_max = u_max1 - 1
    blank = blank % vocab1
    device = log_probs.device

    targets = targets.long()
    # token log-probs: lp_tok[b, t, u] = log_probs[b, t, u, targets[b, u]]
    idx = targets.view(b, 1, u_max, 1).expand(b, t_max, u_max, 1)
    lp_tok = log_probs[:, :, :u_max].gather(3, idx).squeeze(-1)  # [B, T, U]
    lp_blank = log_probs[..., blank]  # [B, T, U+1]

    alpha = log_probs.new_full((b, t_max, u_max1), float("-inf"))
    alpha[:, 0, 0] = 0.0
    if u_max > 0:
        alpha[:, 0, 1:] = torch.cumsum(lp_tok[:, 0], dim=1)
    for t in range(1, t_max):
        alpha[:, t, 0] = alpha[:, t - 1, 0] + lp_blank[:, t - 1, 0]
        for u in range(1, u_max1):
            stay = alpha[:, t - 1, u] + lp_blank[:, t - 1, u]
            emit = alpha[:, t, u - 1] + lp_tok[:, t, u - 1]
            alpha[:, t, u] = torch.logaddexp(stay, emit)

    batch = torch.arange(b, device=device)
    t_idx = logit_lengths.long() - 1
    u_idx = target_lengths.long()
    final = alpha[batch, t_idx, u_idx] + lp_blank[batch, t_idx, u_idx]
    loss = -final

    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"unknown reduction: {reduction}")


def rnnt_loss(
    logits: Tensor,
    targets: Tensor,
    logit_lengths: Tensor,
    target_lengths: Tensor,
    blank: int | None = None,
    reduction: str = "mean",
    use_builtin: bool = True,
) -> Tensor:
    """RNN-T loss wrapper.

    By default delegates to ``torchaudio.functional.rnnt_loss``; pass
    ``use_builtin=False`` to use the pure-PyTorch forward algorithm above.
    """
    if blank is None:
        blank = logits.size(-1) - 1
    if not use_builtin:
        return rnnt_loss_custom(
            logits, targets, logit_lengths, target_lengths, blank, reduction
        )
    import torchaudio

    return torchaudio.functional.rnnt_loss(
        logits.float().contiguous(),
        targets.to(torch.int32),
        logit_lengths.to(torch.int32),
        target_lengths.to(torch.int32),
        blank=blank,
        reduction=reduction,
    )
