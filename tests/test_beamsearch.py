"""Beam search decoding tests."""

import torch

from conformer.model import ConformerTransducer


def build_small_model() -> ConformerTransducer:
    return ConformerTransducer(
        {
            "input_dim": 80,
            "d_model": 64,
            "num_heads": 4,
            "num_layers": 2,
            "conv_kernel_size": 15,
            "ffn_expansion": 4,
            "decoder_dim": 64,
            "joint_dim": 64,
            "vocab_size": 50,
            "dropout": 0.0,
        }
    )


def test_beam1_matches_greedy():
    """beam_size=1 must reproduce greedy decoding with max_symbols_per_step=1.

    The beam search is frame-synchronous (at most one emission per frame), so
    it is exactly equivalent to greedy decoding when greedy is also limited to
    one symbol per frame. With a larger per-frame symbol budget, greedy can
    emit several tokens at one frame and the two may legitimately differ.
    """
    torch.manual_seed(0)
    model = build_small_model().eval()
    features = torch.randn(4, 100, 80)
    lengths = torch.tensor([100, 90, 80, 70])
    greedy = model.greedy_decode(features, lengths, max_symbols_per_step=1)
    beam1 = model.beam_search_decode(features, lengths, beam_size=1)
    assert greedy == beam1


def test_beam4_runs_valid_tokens():
    torch.manual_seed(1)
    model = build_small_model().eval()
    features = torch.randn(2, 120, 80)
    lengths = torch.tensor([120, 96])
    hyps = model.beam_search_decode(features, lengths, beam_size=4)
    assert len(hyps) == 2
    for h in hyps:
        assert isinstance(h, list)
        assert all(isinstance(t, int) for t in h)
        assert all(0 <= t < 50 for t in h)


def test_beam_search_respects_lengths():
    """Shorter utterances must not decode beyond their valid frames."""
    torch.manual_seed(2)
    model = build_small_model().eval()
    features = torch.randn(1, 200, 80)
    long_hyp = model.beam_search_decode(features, torch.tensor([200]), beam_size=4)[0]
    short_hyp = model.beam_search_decode(features, torch.tensor([80]), beam_size=4)[0]
    # valid frames: 200 -> 49, 80 -> 19; emissions bounded by frames
    assert len(long_hyp) <= 49
    assert len(short_hyp) <= 19
