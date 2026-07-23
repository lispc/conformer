"""Conformer Transducer (RNN-T) model wrapper."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .decoder import RNNDecoder
from .encoder import ConformerEncoder
from .joint import JointNetwork


class ConformerTransducer(nn.Module):
    """Full Conformer RNN-T model: encoder + prediction network + joint network.

    Args:
        config: dict with keys (defaults are Conformer-S):
            input_dim, d_model, num_heads, num_layers, conv_kernel_size,
            ffn_expansion, decoder_dim, joint_dim, vocab_size, dropout
    """

    def __init__(self, config: dict):
        super().__init__()
        cfg = {
            "input_dim": 80,
            "d_model": 144,
            "num_heads": 4,
            "num_layers": 16,
            "conv_kernel_size": 32,
            "ffn_expansion": 4,
            "decoder_dim": 320,
            "joint_dim": 320,
            "dropout": 0.1,
        }
        cfg.update(config)
        vocab_size = cfg["vocab_size"]
        self.vocab_size = vocab_size
        self.blank_id = vocab_size  # blank is the last joint output index

        self.encoder = ConformerEncoder(
            input_dim=cfg["input_dim"],
            d_model=cfg["d_model"],
            num_heads=cfg["num_heads"],
            num_layers=cfg["num_layers"],
            conv_kernel_size=cfg["conv_kernel_size"],
            ffn_expansion=cfg["ffn_expansion"],
            dropout=cfg["dropout"],
        )
        self.decoder = RNNDecoder(vocab_size, dim=cfg["decoder_dim"])
        self.joint = JointNetwork(
            cfg["d_model"], cfg["decoder_dim"], cfg["joint_dim"], vocab_size
        )

    def forward(
        self,
        features: Tensor,
        lengths: Tensor,
        targets: Tensor,
        target_lengths: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """
        Args:
            features: [B, T, input_dim]
            lengths: [B]
            targets: [B, U] token ids (no SOS)
            target_lengths: [B]
        Returns:
            logits grid [B, T', U + 1, vocab_size + 1], out_lengths [B]
        """
        enc, out_lengths = self.encoder(features, lengths)
        sos = torch.full(
            (targets.size(0), 1), self.decoder.sos_id,
            dtype=targets.dtype, device=targets.device,
        )
        dec_in = torch.cat([sos, targets], dim=1)  # [B, U+1]
        dec, _ = self.decoder(dec_in)
        logits = self.joint(enc, dec)
        return logits, out_lengths

    @torch.no_grad()
    def greedy_decode(
        self,
        features: Tensor,
        lengths: Tensor,
        max_symbols_per_step: int = 10,
    ) -> list[list[int]]:
        """Greedy RNN-T decoding, one utterance at a time.

        Returns a list of token-id lists (without blank/SOS).
        """
        self.eval()
        enc, out_lengths = self.encoder(features, lengths)
        results: list[list[int]] = []
        for b in range(enc.size(0)):
            t_max = int(out_lengths[b])
            hyp: list[int] = []
            state = None
            token = torch.tensor(
                [self.decoder.sos_id], dtype=torch.long, device=enc.device
            )
            for t in range(t_max):
                enc_t = enc[b : b + 1, t]  # [1, d_model]
                for _ in range(max_symbols_per_step):
                    dec_u, new_state = self.decoder.step(token, state)
                    pred = int(self.joint.step(enc_t, dec_u).argmax(-1).item())
                    if pred == self.blank_id:
                        break
                    hyp.append(pred)
                    token = torch.tensor([pred], dtype=torch.long, device=enc.device)
                    state = new_state
            results.append(hyp)
        return results

    @torch.no_grad()
    def beam_search_decode(
        self,
        features: Tensor,
        lengths: Tensor,
        beam_size: int = 4,
    ) -> list[list[int]]:
        """Prefix beam search decoding, one utterance at a time.

        Frame-synchronous: at each encoder frame every hypothesis is expanded
        by the blank transition (keeps tokens/state) and by the top non-blank
        emissions (advances the decoder state); hypotheses with identical
        prefixes are merged keeping the higher score, and the beam is pruned
        to ``beam_size`` by cumulative log-probability (no length
        normalization — RNN-T blank scores already penalize over-long
        alignments, and raw logprob is the standard choice).

        Returns a list of token-id lists (without blank/SOS).
        """
        self.eval()
        enc, out_lengths = self.encoder(features, lengths)
        results: list[list[int]] = []
        for b in range(enc.size(0)):
            results.append(self._beam_search_single(enc[b], int(out_lengths[b]), beam_size))
        return results

    def _beam_search_single(
        self, enc_b: Tensor, t_max: int, beam_size: int
    ) -> list[int]:
        """Beam search over one utterance's encoder outputs [T', d_model]."""
        device = enc_b.device
        # hypothesis: (token tuple, last token id, decoder state, score)
        Hyps = list[tuple[tuple[int, ...], int, tuple[Tensor, Tensor] | None, float]]
        hyps: Hyps = [((), self.decoder.sos_id, None, 0.0)]
        for t in range(t_max):
            enc_t = enc_b[t].unsqueeze(0)  # [1, d_model]
            # batch the decoder step over all hypotheses in the beam
            last_tokens = torch.tensor(
                [h[1] for h in hyps], dtype=torch.long, device=device
            )
            if all(h[2] is None for h in hyps):
                state = None
            else:
                # blank continuations of the initial hypothesis carry no
                # state; feed the LSTM a zero state for those
                zero = (
                    torch.zeros(1, 1, self.decoder.dim, device=device),
                    torch.zeros(1, 1, self.decoder.dim, device=device),
                )
                state = (
                    torch.cat([h[2][0] if h[2] is not None else zero[0] for h in hyps], dim=1),
                    torch.cat([h[2][1] if h[2] is not None else zero[1] for h in hyps], dim=1),
                )
            dec_out, new_state = self.decoder.step(last_tokens, state)
            logp = F.log_softmax(
                self.joint.step(enc_t, dec_out).float(), dim=-1
            )  # [N, V+1]

            cand: dict[tuple[int, ...], tuple[int, tuple[Tensor, Tensor] | None, float]] = {}
            for i, (seq, last_tok, st, score) in enumerate(hyps):
                lp = logp[i]
                # blank: prefix, last token and decoder state unchanged
                s_blank = score + float(lp[self.blank_id])
                if seq not in cand or cand[seq][2] < s_blank:
                    cand[seq] = (last_tok, st, s_blank)
                # top non-blank emissions: extend prefix, advance decoder state
                topv, topi = lp[: self.blank_id].topk(beam_size)
                for v, k in zip(topv.tolist(), topi.tolist()):
                    key = seq + (k,)
                    s = score + v
                    if key not in cand or cand[key][2] < s:
                        st_i = (new_state[0][:, i : i + 1], new_state[1][:, i : i + 1])
                        cand[key] = (k, st_i, s)
            best = sorted(cand.items(), key=lambda kv: kv[1][2], reverse=True)[:beam_size]
            hyps = [(seq, v[0], v[1], v[2]) for seq, v in best]
        return list(hyps[0][0])

    def count_parameters(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
