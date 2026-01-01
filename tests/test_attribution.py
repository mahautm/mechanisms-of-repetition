"""CPU tests for repetition/attribution on tiny random models of the four families (float32)."""
import numpy as np
import pandas as pd
import pytest
import torch
from transformers import (AutoModelForCausalLM, GPTNeoXConfig, LlamaConfig, Olmo2Config, OlmoConfig)

from repetition.attribution import (ComponentCapture, build_readouts, pad_batch, readout_table, run_dla)
from repetition.attribution.dla import final_norm_params
from repetition.core.arch import ModelSpec, get_module
from repetition.core.hooks import capture_z, head_contribution

D, H, L, V = 64, 4, 2, 97
FAMS = ["gpt_neox", "gpt_neox_seq", "olmo", "olmo2", "llama"]


def tiny(fam):
    common = dict(hidden_size=D, num_attention_heads=H, num_hidden_layers=L, vocab_size=V,
                  intermediate_size=128, max_position_embeddings=512, eos_token_id=0, pad_token_id=1)
    cfg = {"gpt_neox": lambda: GPTNeoXConfig(**common),
           "gpt_neox_seq": lambda: GPTNeoXConfig(**common, use_parallel_residual=False),
           "olmo": lambda: OlmoConfig(**common),
           "olmo2": lambda: Olmo2Config(**common),
           "llama": lambda: LlamaConfig(**common, num_key_value_heads=2)}[fam]()
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg).eval()
    with torch.no_grad():   # non-trivial norm gains/biases and b_O, so the constants are exercised
        for n, p in m.named_parameters():
            if "norm" in n or n.endswith(".bias"):
                p.add_(0.3 * torch.randn_like(p))
    family = "gpt_neox" if fam.startswith("gpt_neox") else fam
    spec = ModelSpec(key=f"tiny-{fam}", hf_id="none", family=family, tokens_per_step=1, pad_token_id=1,
                     expect=dict(n_layers=L, n_heads=H))
    return m, spec


class Tok:
    pad_token_id, eos_token_id, bos_token_id = 1, 0, None


def _batch(seed=1):
    g = torch.Generator().manual_seed(seed)
    seqs = [torch.randint(2, V, (n,), generator=g).tolist() for n in (5, 9, 12)]
    return seqs


def _capture_all(m, spec, seqs, side="left"):
    ids, mask, pos, offs = pad_batch(seqs, 1, side)
    rows = torch.tensor([i for i, s in enumerate(seqs) for _ in s])
    cols = torch.tensor([offs[i] + t for i, s in enumerate(seqs) for t in range(len(s))])
    cap = ComponentCapture(m, spec)
    return cap, cap(ids, mask, rows, cols, pos), (ids, mask, pos, rows, cols)


@pytest.mark.parametrize("fam", FAMS)
def test_head_sum_equals_o_proj(fam):
    """Sum_h c_h + b_O == o_proj output; olmo2 also: Sum_h gamma*c_h/rms(o) == post_attention_layernorm(o)."""
    m, spec = tiny(fam)
    cap, comp, (ids, mask, pos, rows, cols) = _capture_all(m, spec, _batch())
    for l in range(L):
        o = get_module(m, spec.paths["o_proj"].format(i=l))
        ref = comp.heads_raw[:, l].sum(1) + (o.bias if o.bias is not None else 0)
        torch.testing.assert_close(ref, comp.o_out[:, l], atol=1e-5, rtol=1e-4)
        if spec.paths["post_attn_norm"]:
            pn = get_module(m, spec.paths["post_attn_norm"].format(i=l))
            torch.testing.assert_close(comp.heads[:, l].sum(1), pn(comp.o_out[:, l]), atol=1e-5, rtol=1e-4)
        else:
            torch.testing.assert_close(comp.heads, comp.heads_raw)
    # same semantics as core.hooks.head_contribution
    with capture_z(m, spec, [1]) as z, torch.no_grad():
        m.base_model(input_ids=ids, attention_mask=mask, position_ids=pos)
    c_ref = head_contribution(m, spec, 1, z[1], H)[rows, cols]
    torch.testing.assert_close(comp.heads_raw[:, 1], c_ref, atol=1e-5, rtol=1e-4)
    assert all(v < 1e-4 for v in comp.errors.values())


@pytest.mark.parametrize("fam", FAMS)
@pytest.mark.parametrize("side", ["left", "right"])
def test_components_reconstruct_x_L(fam, side):
    m, spec = tiny(fam)
    seqs = _batch()
    cap, comp, (ids, mask, pos, rows, cols) = _capture_all(m, spec, seqs, side)
    C, labels = comp.stack()
    assert len(labels) == C.shape[1] == 1 + L * (H + 1 + (spec.family == "gpt_neox"))
    torch.testing.assert_close(C.sum(1), comp.x_L, atol=1e-4, rtol=1e-4)
    # padded readout == unpadded single-sequence forward; logits == the model's own logits
    for i, s in enumerate(seqs):
        with torch.no_grad():
            full = m(torch.tensor([s])).logits[0]
        sel = rows == i
        torch.testing.assert_close(cap.logits(comp)[sel], full, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("fam", FAMS)
def test_dla_reconstructs_logits(fam):
    m, spec = tiny(fam)
    seqs = _batch(2)
    ro = pd.DataFrame(dict(seq_idx=[0, 1, 1, 2, 2], pos=[3, 2, 7, 0, 10], ctok=[5, 6, 7, 8, 9],
                           prompt_id=[10, 11, 11, 12, 12], condition="natural", cond="raw32", k=[0, 0, 1, 0, 1]))
    ro["cycle_toks"] = [[5, 2], [6], [7, 30], [], [9]]
    df = run_dla(m, spec, Tok, seqs, ro, batch_size=2, direct=True)
    r = readout_table(df)
    assert len(r) == len(ro)
    # Sum LD == the real margin; components + constants == real logits
    tot = df.groupby("readout_id").ld.sum()
    np.testing.assert_allclose(tot.to_numpy(), r.margin.to_numpy(), atol=1e-4)
    np.testing.assert_allclose(r.total_ld, r.margin, atol=1e-4)
    assert (r.recon_err < 1e-4).all()
    for row in r.itertuples():
        s = seqs[ro.seq_idx[row.readout_id]]
        with torch.no_grad():
            lg = m(torch.tensor([s[: ro.pos[row.readout_id] + 1]])).logits[0, -1]
        d = df[df.readout_id == row.readout_id]
        assert abs(d.dla_ctok.sum() - lg[row.ctok].item()) < 1e-4
        assert abs(d.dla_ntok.sum() - lg[row.ntok].item()) < 1e-4
        masked = lg.clone()
        masked[row.ctok] = -1e9
        assert row.ntok == int(masked.argmax())
        assert row.ntok_all not in set(ro.cycle_toks[row.readout_id]) | {row.ctok}
        assert row.mismatch == (int(lg.argmax()) != s[ro.pos[row.readout_id] + 1])
    # layer/head labels: heads 0..H-1 per layer, one mlp per layer, embed at layer -1
    hd = df[(df.readout_id == 0) & (df.component == "head")]
    assert sorted(zip(hd.layer, hd["head"])) == [(l, h) for l in range(L) for h in range(H)]
    comps = set(df.component)
    assert {"embed", "head", "mlp"} <= comps
    assert ("attn_bias" in comps) == (spec.family == "gpt_neox")
    assert ("final_norm_bias" in comps) == (spec.family == "gpt_neox")
    # exact direct effect: removing one component from the final-norm input, by brute force
    fn = final_norm_params(m, spec)
    cap = ComponentCapture(m, spec)
    ids, mask, pos, offs = pad_batch([seqs[1][:8]], 1)
    comp = cap(ids, mask, torch.tensor([0]), torch.tensor([offs[0] + 7]), pos)
    C, lab = comp.stack()
    W = get_module(m, spec.paths["unembed"]).weight
    row = r[r.readout_id == 2].iloc[0]
    full = W[row.ctok] @ fn(comp.x_L[0])
    for ci in (0, 3, C.shape[1] - 1):
        want = full - W[row.ctok] @ fn(comp.x_L[0] - C[0, ci])
        got = df[df.readout_id == 2].de_ctok.iloc[ci]
        assert abs(got - want.item()) < 1e-4


# ---------------------------------------------------------------- positions
def _rows():
    P1 = [20, 21, 22, 23]
    cyc = [31, 32, 33]
    return P1, cyc, [
        # period-3 loop starting at gen index 1, 4 copies
        dict(prompt_id=1, cond="raw32", prompt_len=4, gen=[40] + cyc * 4),
        # eos-cut: loop then EOS (0) then junk -> only 2 copies survive
        dict(prompt_id=2, cond="raw32", prompt_len=4, gen=[41, 42] + cyc * 2 + [0, 9, 9, 9, 9, 9]),
        # no loop
        dict(prompt_id=3, cond="raw32", prompt_len=4, gen=[50, 51, 52, 53, 54, 55]),
        # period-1 run (needs >= 4 tokens for the paper's criterion)
        dict(prompt_id=4, cond="raw32", prompt_len=4, gen=[60, 61, 7, 7, 7, 7, 7]),
        dict(prompt_id=1, cond="icl", prompt_len=8, gen=[]),
    ]


def test_positions():
    P1, cyc, rows = _rows()
    prompts = {(1, "raw32"): P1, (2, "raw32"): [24, 25, 26, 27], (3, "raw32"): [28, 29, 30, 34],
               (4, "raw32"): [35, 36, 37, 38], (1, "icl"): P1 + P1}
    ro = build_readouts(rows, prompts, eos_id=0, vocab_size=V, seed=0)
    t = ro.table
    seq = lambda r: ro.seqs[r.seq_idx]
    # every readout predicts its stored next token (null aside)
    for r in t[t.condition != "null"].itertuples():
        assert seq(r)[r.pos + 1] == r.ctok == r.stored_tok
    nat = t[t.condition == "natural"]
    a = nat[nat.prompt_id == 1].sort_values("k")
    assert a.k.tolist() == [0, 1, 2, 3] and a.period.iloc[0] == 3 and a.onset.iloc[0] == 1
    assert a.pos.tolist() == [4 + 1 + 3 * k - 1 for k in range(4)] and set(a.ctok) == {31}
    b = nat[nat.prompt_id == 2]
    assert b.k.tolist() == [0, 1] and 0 not in ro.seqs[b.seq_idx.iloc[0]]          # cut at EOS
    sk = ro.skipped
    assert set(sk[(sk.prompt_id == 2) & (sk.condition == "natural")].k) == {2, 3}
    assert (sk[(sk.prompt_id == 3) & (sk.condition == "natural")].reason == "no_cycle").all()
    c = nat[nat.prompt_id == 4]
    assert c.period.iloc[0] == 1 and c.onset.iloc[0] == 2 and c.pos.tolist() == [4 + 2 - 1, 4 + 3 - 1, 4 + 4 - 1,
                                                                                  4 + 5 - 1]
    # ICL: P tiled, read at k*|P| - 1, one per prompt with a rebuilt prompt
    icl = t[t.condition == "icl"]
    i1 = icl[icl.prompt_id == 1]
    assert i1.k.tolist() == [1, 2, 3] and i1.pos.tolist() == [3, 7, 11] and set(i1.ctok) == {20}
    assert ro.seqs[i1.seq_idx.iloc[0]] == (P1 * 4)[:13]
    assert set(icl.prompt_id) == {1, 2, 3, 4}
    # cycle-ICL: cycle tiled, no prefix
    ci = t[(t.condition == "cycle_icl") & (t.prompt_id == 1)]
    assert ci.pos.tolist() == [2, 5, 8] and ro.seqs[ci.seq_idx.iloc[0]] == (cyc * 4)[:10]
    # nocycle: before the onset for loops, anywhere otherwise; ctok = the greedy token
    nc = t[t.condition == "nocycle"].set_index("prompt_id")
    assert nc.loc[1].pos == 4 + 0 - 1 and nc.loc[1].ctok == 40
    assert 3 <= nc.loc[3].pos < 3 + 6
    # null: same position as its natural pair, a different token outside the cycle, natural ctok excluded
    nl = t[t.condition == "null"]
    assert len(nl) == len(nat)
    for r in nl.itertuples():
        p = t.loc[r.pair_readout]
        assert (r.seq_idx, r.pos, r.k) == (p.seq_idx, p.pos, p.k) and r.excl_tok == p.ctok
        assert r.ctok not in p.cycle_toks
    # deterministic
    ro2 = build_readouts(rows, prompts, eos_id=0, vocab_size=V, seed=0)
    pd.testing.assert_frame_equal(ro.table, ro2.table)
    # bos is prefixed and positions shift by one
    pb = {k: [3] + v for k, v in prompts.items()}
    rb = build_readouts(rows, pb, eos_id=0, bos=[3], vocab_size=V).table
    ib = rb[(rb.condition == "icl") & (rb.prompt_id == 1)]
    assert ib.pos.tolist() == [4, 8, 12]


def test_positions_feed_dla():
    m, spec = tiny("gpt_neox")
    P1, cyc, rows = _rows()
    prompts = {(1, "raw32"): P1, (2, "raw32"): [24, 25, 26, 27], (3, "raw32"): [28, 29, 30, 34],
               (4, "raw32"): [35, 36, 37, 38], (1, "icl"): P1 + P1}
    ro = build_readouts(rows, prompts, eos_id=0, vocab_size=V)
    df = run_dla(m, spec, Tok, ro.seqs, ro.table, batch_size=3)
    r = readout_table(df)
    assert len(r) == len(ro.table)
    np.testing.assert_allclose(r.total_ld, r.margin, atol=1e-4)
    # null rows share the natural competitor
    rt = r.set_index("readout_id")
    for x in ro.table[ro.table.condition == "null"].itertuples():
        assert rt.loc[x.readout_id].ntok == rt.loc[x.pair_readout].ntok
