import numpy as np
import torch
from transformers import RepetitionPenaltyLogitsProcessor
from repetition.token_scores import layout, score_batch, token_types


def test_types_whole_word():
    toks = [b"The", b" elect", b"rom", b"agnet", b" don", b"'t", b".\n", b"\n", b" 1", b",", b"000", b"   ", b" \xe2\x82", None]
    ty, ws = token_types(range(len(toks)), lambda i: toks[i])
    assert ty == ["function", "content", "content", "content", "function", "function", "newline", "newline", "number", "punct",
                  "number", "other", "other", "other"]
    assert ws[1:6] == [True, False, False, True, False]


def test_icl_seam():
    toks = [b"The", b" cat", b" of", b"The", b" cat", b" of"]
    ty, ws = token_types(range(6), lambda i: toks[i], (0, 3))
    assert ty == ["function", "content", "function"] * 2 and all(ws)


def test_layout():
    x = layout([9, 1, 2, 3, 1, 2, 3, 1], 1, [1, 2, 3])
    assert x["copies_before"].tolist() == [-1, 0, 0, 0, 1, 1, 1, 2] and x["offset"].tolist() == [-1, 0, 1, 2, 0, 1, 2, 0]
    assert x["n_prev"].tolist() == [-1, 0, 0, 0, 0, 1, 1, 1]      # first token of a copy is one transition behind


class Toy(torch.nn.Module):
    def __init__(self, V=50):
        super().__init__()
        self.e = torch.nn.Embedding(V, V, _weight=torch.randn(V, V, generator=torch.Generator().manual_seed(0)) * 3)

    def forward(self, input_ids, **k):
        return type("O", (), dict(logits=self.e(input_ids)))


@torch.no_grad()
def test_scores_match_reference():
    m, seqs = Toy(), [[3, 4, 5, 3, 4, 5, 3], [7, 8, 7]]
    for x, r in zip(seqs, score_batch(m, seqs, 0, "cpu")):
        for t in range(1, len(x)):
            s = m.e.weight[x[t - 1]].detach()
            p = torch.softmax(s, -1)
            o = p.argsort(descending=True)
            above = p[o].cumsum(0) - p[o]
            for q in (50, 90):
                keep = o[above < q / 100]
                want = float(p[x[t]] / p[keep].sum()) if x[t] in keep.tolist() else 0.0
                assert abs(r[f"q{q}"][t - 1] - want) < 1e-5
            assert abs(r["p_tok"][t - 1] - float(p[x[t]])) < 1e-6
            pen = RepetitionPenaltyLogitsProcessor(1.2)(torch.tensor([x[:t]]), s[None].clone())
            assert bool(r["rp_top"][t - 1]) == (int(pen.argmax()) == x[t])
