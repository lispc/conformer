"""RNN-T loss tests: custom forward algorithm vs torchaudio builtin."""

import torch
import torchaudio

from conformer.loss import rnnt_loss, rnnt_loss_custom


def make_case(seed: int, b: int, t: int, u: int, v: int):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(b, t, u + 1, v + 1, generator=g)
    targets = torch.randint(0, v, (b, u), generator=g)
    target_lengths = torch.randint(1, u + 1, (b,), generator=g)
    logit_lengths = torch.tensor(
        [torch.randint(int(ul), t + 1, (1,), generator=g).item() for ul in target_lengths]
    )
    # torchaudio requires padded dims to equal the batch-max lengths
    target_lengths[0] = u
    logit_lengths[0] = t
    return logits, targets, logit_lengths, target_lengths, v


def test_matches_torchaudio():
    for seed, (b, t, u, v) in enumerate([(3, 12, 8, 7), (2, 6, 4, 5), (4, 12, 1, 3), (1, 3, 2, 7)]):
        logits, targets, ll, tl, v = make_case(seed, b, t, u, v)
        custom = rnnt_loss_custom(logits, targets, ll, tl, blank=v, reduction="mean")
        ref = torchaudio.functional.rnnt_loss(
            logits, targets.int(), ll.int(), tl.int(), blank=v, reduction="mean"
        )
        assert torch.allclose(custom, ref, atol=1e-4), (
            f"case {seed}: custom {custom.item()} vs torchaudio {ref.item()}"
        )


def test_wrapper_builtin_flag_agrees():
    logits, targets, ll, tl, v = make_case(10, 3, 12, 8, 7)
    a = rnnt_loss(logits, targets, ll, tl, blank=v, use_builtin=True)
    b = rnnt_loss(logits, targets, ll, tl, blank=v, use_builtin=False)
    assert torch.allclose(a, b, atol=1e-4)


def test_reductions():
    logits, targets, ll, tl, v = make_case(11, 3, 12, 8, 7)
    none = rnnt_loss_custom(logits, targets, ll, tl, blank=v, reduction="none")
    assert none.shape == (3,)
    assert torch.allclose(
        none.mean(), rnnt_loss_custom(logits, targets, ll, tl, blank=v, reduction="mean")
    )
    assert torch.allclose(
        none.sum(), rnnt_loss_custom(logits, targets, ll, tl, blank=v, reduction="sum")
    )


def test_gradient_flows():
    logits, targets, ll, tl, v = make_case(12, 3, 12, 8, 7)
    logits.requires_grad_(True)
    loss = rnnt_loss_custom(logits, targets, ll, tl, blank=v)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()

    logits2, targets, ll, tl, v = make_case(13, 3, 12, 8, 7)
    logits2.requires_grad_(True)
    loss2 = rnnt_loss(logits2, targets, ll, tl, blank=v, use_builtin=True)
    loss2.backward()
    assert torch.isfinite(logits2.grad).all()
