"""LM and shallow-fusion tests."""

import torch

from conformer.model import ConformerTransducer
from lm.model import LSTMLanguageModel
from train_lm import evaluate_ppl


def build_small_lm(vocab_size: int = 50) -> LSTMLanguageModel:
    return LSTMLanguageModel(vocab_size, hidden=32, num_layers=2, dropout=0.0)


def build_small_model(vocab_size: int = 50) -> ConformerTransducer:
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
            "vocab_size": vocab_size,
            "dropout": 0.0,
        }
    )


def test_lm_shapes():
    lm = build_small_lm()
    assert lm.bos_id == 50
    tokens = torch.randint(0, 51, (2, 7))  # 51 = bos allowed as input
    logits = lm(tokens)
    assert logits.shape == (2, 7, 50)
    logp, state = lm.step(torch.tensor([lm.bos_id, 3]))
    assert logp.shape == (2, 50)
    assert state[0].shape == (2, 2, 32)  # [layers, B, hidden]
    logp2, state2 = lm.step(torch.tensor([4, 5]), state)
    assert logp2.shape == (2, 50)
    print(f"\nsmall LM parameters: {lm.count_parameters():,}")


def test_lm_ppl_runs(tmp_path):
    lm = build_small_lm().eval()
    tok_file = tmp_path / "dev.txt"
    tok_file.write_text("HELLO WORLD\nTHIS IS A TEST\n")

    class FakeTok:
        def encode(self, text):
            return [hash(w) % 50 for w in text.split()]

    tok_ppl, word_ppl = evaluate_ppl(lm, str(tok_file), FakeTok(), torch.device("cpu"))
    assert tok_ppl > 1.0 and word_ppl > 1.0
    assert tok_ppl != float("inf")


def test_shallow_fusion_runs():
    torch.manual_seed(0)
    model = build_small_model().eval()
    lm = build_small_lm().eval()
    features = torch.randn(2, 120, 80)
    lengths = torch.tensor([120, 96])
    hyps = model.beam_search_decode(features, lengths, beam_size=4, lm=lm, lm_weight=0.3)
    assert len(hyps) == 2
    for h in hyps:
        assert all(0 <= t < 50 for t in h)


def test_lm_weight_zero_identical_to_plain_beam():
    torch.manual_seed(1)
    model = build_small_model().eval()
    lm = build_small_lm().eval()
    features = torch.randn(2, 120, 80)
    lengths = torch.tensor([120, 96])
    plain = model.beam_search_decode(features, lengths, beam_size=4)
    fused0 = model.beam_search_decode(features, lengths, beam_size=4, lm=lm, lm_weight=0.0)
    none_lm = model.beam_search_decode(features, lengths, beam_size=4, lm=None, lm_weight=0.5)
    assert plain == fused0 == none_lm
