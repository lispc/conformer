"""Model tests: shapes, length arithmetic, mask correctness, params, backward, greedy."""

from pathlib import Path

import torch
import yaml

from conformer.loss import rnnt_loss
from conformer.model import ConformerTransducer
from conformer.subsampling import Conv2dSubsampling

ROOT = Path(__file__).resolve().parents[1]


def build_model() -> ConformerTransducer:
    with open(ROOT / "configs" / "conformer_s_100h.yaml") as f:
        cfg = yaml.safe_load(f)
    return ConformerTransducer(cfg["model"])


def test_subsampling_length_arithmetic():
    for t_in in [1, 5, 100, 320, 400, 999]:
        lengths = torch.tensor([t_in])
        out = Conv2dSubsampling.output_lengths(lengths).item()
        # mirror the conv arithmetic: kernel 3, stride 2, no padding, twice
        expected = (t_in - 3) // 2 + 1
        expected = (expected - 3) // 2 + 1
        assert out == max(expected, 0) or out == expected


def test_encoder_output_shapes():
    model = build_model()
    b, t = 2, 400
    features = torch.randn(b, t, 80)
    lengths = torch.tensor([400, 320])
    enc, out_lengths = model.encoder(features, lengths)
    assert enc.shape == (b, 99, 144)  # ((400-3)//2+1-3)//2+1 = 99
    assert out_lengths.tolist() == [99, 79]


def test_forward_grid_shapes():
    model = build_model()
    features = torch.randn(2, 200, 80)
    lengths = torch.tensor([200, 150])
    targets = torch.randint(0, 1000, (2, 10))
    target_lengths = torch.tensor([10, 7])
    logits, out_lengths = model(features, lengths, targets, target_lengths)
    assert logits.shape == (2, 49, 11, 1001)
    assert out_lengths.tolist() == [49, 36]


def test_padding_invariance():
    """Trailing padding must not change outputs at valid positions."""
    torch.manual_seed(0)
    model = build_model().eval()
    t = 300
    x = torch.randn(1, t, 80)
    enc_full, len_full = model.encoder(x, torch.tensor([t]))

    pad = 60
    x_padded = torch.cat([x, torch.zeros(1, pad, 80)], dim=1)
    # length must stay the true length: padded frames are masked out
    enc_pad, len_pad = model.encoder(x_padded, torch.tensor([t]))

    l = int(len_full[0])
    assert int(len_pad[0]) == l
    torch.testing.assert_close(enc_pad[0, :l], enc_full[0, :l], atol=1e-4, rtol=1e-4)


def test_parameter_count():
    model = build_model()
    n = model.count_parameters()
    print(f"\nConformer-S parameter count: {n:,}")
    assert 9_000_000 <= n <= 12_000_000


def test_backward_finite_grads():
    model = build_model()
    features = torch.randn(2, 120, 80)
    lengths = torch.tensor([120, 100])
    targets = torch.randint(0, 1000, (2, 8))
    target_lengths = torch.tensor([8, 5])
    logits, out_lengths = model(features, lengths, targets, target_lengths)
    loss = rnnt_loss(
        logits, targets, out_lengths, target_lengths,
        blank=model.blank_id, use_builtin=False,
    )
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)
    assert all(torch.isfinite(g).all() for g in grads)


def test_greedy_decode_runs():
    model = build_model()
    features = torch.randn(2, 80, 80)
    lengths = torch.tensor([80, 60])
    hyps = model.greedy_decode(features, lengths, max_symbols_per_step=3)
    assert len(hyps) == 2
    assert all(isinstance(h, list) for h in hyps)
    assert all(0 <= i < 1000 for h in hyps for i in h)
