"""CPU tests for repetition/ablate.py on tiny random float32 models of the four families."""
import json

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import AutoModelForCausalLM, GPTNeoXConfig, LlamaConfig, Olmo2Config, OlmoConfig

from repetition import ablate as A
from repetition.attribution import ComponentCapture, pad_batch
from repetition.core.arch import ModelSpec, get_module
from repetition.core.generate import Decoding, generate
from repetition.core.hooks import ablate as core_ablate

D, H, L, V = 64, 4, 3, 97
FAMS = ["gpt_neox", "olmo", "olmo2", "llama"]


def tiny(fam):
    common = dict(hidden_size=D, num_attention_heads=H, num_hidden_layers=L, vocab_size=V,
                  intermediate_size=128, max_position_embeddings=512, eos_token_id=0, pad_token_id=1)
    cfg = {"gpt_neox": lambda: GPTNeoXConfig(**common),
           "olmo": lambda: OlmoConfig(**common),
           "olmo2": lambda: Olmo2Config(**common),
           "llama": lambda: LlamaConfig(**common, num_key_value_heads=2)}[fam]()   # GQA: 4 query, 2 kv heads
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n or n.endswith(".bias"):
                p.add_(0.3 * torch.randn_like(p))
    spec = ModelSpec(key=f"tiny-{fam}", hf_id="none", family=fam, tokens_per_step=1, pad_token_id=1,
                     expect=dict(n_layers=L, n_heads=H))
    return m, spec


class Tok:
    pad_token_id, eos_token_id, bos_token_id = 1, 0, None


def _seqs(seed=1, lens=(5, 9, 12)):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(2, V, (n,), generator=g).tolist() for n in lens]


def _logits(m, seqs, side="left"):
    ids, mask, pos, offs = pad_batch(seqs, 1, side)
    with torch.no_grad():
        return m(input_ids=ids, attention_mask=mask, position_ids=pos).logits, (ids, mask, pos, offs)


# ---------------------------------------------------------------- hooks
@pytest.mark.parametrize("fam", FAMS)
def test_null_rows_reproduce_unhooked_exactly(fam):
    m, spec = tiny(fam)
    seqs = _seqs()
    ref, (ids, mask, pos, _) = _logits(m, seqs)
    for mode in ("zero", "mean") + (("freeze_rms",) if fam == "olmo2" else ()):
        mz = torch.randn(L, D) if mode == "mean" else None
        with A.HeadMasker(m, spec, mode, mz) as hm, torch.no_grad():
            hm.set(torch.ones(len(seqs), L, H, dtype=torch.bool))
            a = m(input_ids=ids, attention_mask=mask, position_ids=pos).logits
            # rows 0 and 2 null, row 1 ablated: the null rows are bit-identical to the unhooked model
            keep = torch.ones(len(seqs), L, H, dtype=torch.bool)
            keep[1, 1, 2] = False
            hm.set(keep)
            b = m(input_ids=ids, attention_mask=mask, position_ids=pos).logits
        assert torch.equal(a, ref)
        assert torch.equal(b[0], ref[0]) and torch.equal(b[2], ref[2])
        assert not torch.allclose(b[1], ref[1])


@pytest.mark.parametrize("fam", FAMS)
@pytest.mark.parametrize("mode", ["zero", "mean"])
def test_masker_matches_core_hooks(fam, mode):
    """Per-row vectorised masks == core.hooks.ablate (o_proj_prehook) applied to the same head."""
    m, spec = tiny(fam)
    seqs = _seqs(2)
    ids, mask, pos, _ = pad_batch(seqs, 1)
    mz = torch.randn(L, D)
    with torch.no_grad():
        for l, heads in ((0, [1]), (2, [0, 3])):
            with core_ablate(m, spec, l, heads, D // H, mode=mode, mean=mz[l] if mode == "mean" else None):
                ref = m(input_ids=ids, attention_mask=mask, position_ids=pos).logits
            with A.HeadMasker(m, spec, mode, mz if mode == "mean" else None) as hm:
                hm.set(A.keep_from_heads([(l, h) for h in heads], L, H)[None])
                got = m(input_ids=ids, attention_mask=mask, position_ids=pos).logits
            assert torch.equal(got, ref)


@pytest.mark.parametrize("fam", FAMS)
def test_zero_all_heads_leaves_only_bias(fam):
    m, spec = tiny(fam)
    ids, mask, pos, _ = pad_batch(_seqs(), 1)
    o = get_module(m, spec.paths["o_proj"].format(i=1))
    st = {}
    h = o.register_forward_hook(lambda mod, a, out: st.__setitem__("o", out))
    try:
        with A.HeadMasker(m, spec, "zero") as hm, torch.no_grad():
            hm.set(A.keep_from_heads([(1, k) for k in range(H)], L, H)[None])
            m(input_ids=ids, attention_mask=mask, position_ids=pos)
    finally:
        h.remove()
    want = (o.bias if o.bias is not None else torch.zeros(D)).expand_as(st["o"])
    assert torch.equal(st["o"], want)
    assert (o.bias is not None) == (fam == "gpt_neox")


def test_freeze_rms_subtracts_frozen_head_write():
    """olmo2: freeze_rms changes the residual write of layer l by exactly -gamma*c_h/rms(o_clean)
    (= -ComponentCapture.heads[l, h]); zero ablation does not (the norm rescales)."""
    m, spec = tiny("olmo2")
    seqs = _seqs()
    ids, mask, pos, offs = pad_batch(seqs, 1)
    rows = torch.tensor([i for i, s in enumerate(seqs) for _ in s])
    cols = torch.tensor([offs[i] + t for i, s in enumerate(seqs) for t in range(len(s))])
    comp = ComponentCapture(m, spec)(ids, mask, rows, cols, pos)
    pn = get_module(m, spec.paths["post_attn_norm"].format(i=1))
    st, outs = {}, {}
    for mode in ("clean", "freeze_rms", "zero"):
        with A.HeadMasker(m, spec, "zero" if mode == "clean" else mode) as hm, torch.no_grad():
            # registered after the masker's own hook, so it sees the modified residual write
            h_ = pn.register_forward_hook(lambda mod, a, out: st.__setitem__("w", out[rows, cols]))
            try:
                hm.set(None if mode == "clean" else A.keep_from_heads([(1, 2)], L, H)[None])
                m(input_ids=ids, attention_mask=mask, position_ids=pos)
            finally:
                h_.remove()
        outs[mode] = st["w"]
    torch.testing.assert_close(outs["freeze_rms"] - outs["clean"], -comp.heads[:, 1, 2], atol=1e-5, rtol=1e-4)
    assert not torch.allclose(outs["zero"] - outs["clean"], -comp.heads[:, 1, 2], atol=1e-3)
    m2, spec2 = tiny("llama")
    with pytest.raises(AssertionError):
        A.HeadMasker(m2, spec2, "freeze_rms")


# ---------------------------------------------------------------- teacher-forced engine
def _rows_prompts():
    P = [20, 21, 22, 23, 24, 25]
    cyc = [31, 32, 33]
    rows = [dict(prompt_id=1, cond="raw32", prompt_len=6, gen=[40] + cyc * 4),
            dict(prompt_id=2, cond="raw32", prompt_len=6, gen=[50, 51, 52, 53, 54, 55]),
            dict(prompt_id=1, cond="raw64", prompt_len=12, gen=[44, 45] + [7, 8] * 4 + [0, 9]),
            dict(prompt_id=1, cond="icl", prompt_len=12, gen=P * 2),
            dict(prompt_id=2, cond="icl", prompt_len=12, gen=[60, 61, 62] * 3)]
    prompts = {(1, "raw32"): P, (2, "raw32"): [26, 27, 28, 29, 30, 34], (1, "raw64"): P + [70, 71, 72, 73, 74, 75],
               (1, "icl"): P + P, (2, "icl"): [26, 27, 28, 29, 30, 34] * 2}
    return rows, prompts


def _inputs():
    rows, prompts = _rows_prompts()
    return A.build_tf_inputs(rows, prompts, eos_id=0, vocab_size=V, region_conds=("raw64", "icl"))


def _brute(m, spec, seq, heads, mode, mz=None):
    """Unbatched forward of one sequence with heads ablated through core.hooks (freeze_rms via HeadMasker)."""
    from contextlib import ExitStack
    with torch.no_grad(), ExitStack() as st:
        if mode == "freeze_rms":
            hm = st.enter_context(A.HeadMasker(m, spec, mode))
            hm.set(A.keep_from_heads(heads, L, H)[None] if heads else None)
        else:
            for l in sorted({l for l, _ in heads}):
                st.enter_context(core_ablate(m, spec, l, [h for l2, h in heads if l2 == l], D // H, mode=mode,
                                             mean=None if mz is None else mz[l]))
        return m(torch.tensor([seq])).logits[0].float()


@pytest.mark.parametrize("fam", FAMS)
def test_teacher_forced_matches_brute_force(fam):
    m, spec = tiny(fam)
    inp = _inputs()
    ro = inp.readouts
    assert {"natural", "icl", "cycle_icl", "nocycle", "null"} <= set(ro.condition)
    assert set(inp.regions.cond) == {"raw64", "icl"}
    modes = ["zero", "mean"] + (["freeze_rms"] if fam == "olmo2" else [])
    mz = torch.randn(L, D) * 0.5
    masks = A.single_head_masks([1, 2], H)
    for mode in modes:
        kw = dict(mode=mode, mean_z=mz if mode == "mean" else None)
        df, info = A.teacher_forced(m, spec, Tok, inp, masks, token_budget=150, **kw)    # several batches/groups
        assert info["null_err"] < 1e-4
        r = df[df.level == "readout"]
        assert len(r) == len(ro) * len(masks)
        # resume from the lowest ablated layer == full forward
        df0, _ = A.teacher_forced(m, spec, Tok, inp, masks, resume=False, **kw)
        k = ["level", "readout_id", "set", "region", "prompt_id", "cond"]
        a, b = df.sort_values(k).reset_index(drop=True), df0.sort_values(k).reset_index(drop=True)
        np.testing.assert_allclose(a.delta.to_numpy(), b.delta.to_numpy(), atol=1e-4, equal_nan=True)
        np.testing.assert_allclose(a.d_logp.to_numpy(), b.d_logp.to_numpy(), atol=1e-4, equal_nan=True)
        # brute force at a few readouts / masks
        rid = ro.readout_id[ro.condition.isin(["natural", "icl", "null"])].tolist()[:4]
        for lab, heads in (("L1H0", [(1, 0)]), ("L2H3", [(2, 3)])):
            for i in rid:
                x = ro.loc[i]
                s = inp.seqs[x.seq_idx]
                cl = _brute(m, spec, s, [], mode)[x.pos]
                ab = _brute(m, spec, s, heads, mode, mz if mode == "mean" else None)[x.pos]
                row = r[(r.readout_id == i) & (r.set == lab)].iloc[0]
                excl = cl.clone()
                excl[[x.ctok, x.excl_tok]] = -1e9
                assert row.ntok == int(excl.argmax())
                want = (ab[x.ctok] - ab[row.ntok]) - (cl[x.ctok] - cl[row.ntok])
                assert abs(row.delta - want.item()) < 1e-4, (mode, lab, i)
                lp = lambda z: torch.log_softmax(z, -1)[x.ctok].item()
                assert abs(row.d_logp - (lp(ab) - lp(cl))) < 1e-4
                assert row.flip == float(ab.argmax() != cl.argmax())
                assert row.ld_clean == pytest.approx((cl[x.ctok] - cl[row.ntok]).item(), abs=1e-4)
                assert (row.layer, row["head"]) == heads[0]
        # region 'cont' of the raw64 sequence, brute force
        rg = inp.regions[inp.regions.cond == "raw64"].iloc[0]
        s = inp.seqs[rg.seq_idx]
        cl, ab = _brute(m, spec, s, [], mode)[:-1], _brute(m, spec, s, [(2, 1)], mode,
                                                           mz if mode == "mean" else None)[:-1]
        tgt = torch.tensor(s[1:])
        lp = lambda z: torch.log_softmax(z, -1).gather(-1, tgt[:, None])[:, 0]
        cont = torch.arange(1, len(s)) >= rg.prompt_len
        want = (lp(ab) - lp(cl))[cont].mean().item()
        got = df[(df.level == "region") & (df.cond == "raw64") & (df.region == "cont") & (df.set == "L2H1")]
        assert len(got) == 1 and abs(got.d_logp.iloc[0] - want) < 1e-4
        assert got.n_pos.iloc[0] == int(cont.sum())


def test_teacher_forced_sets_and_meta():
    """Multi-layer sets (top-k): one row per (readout, set), layer/head = -1, meta columns carried."""
    m, spec = tiny("gpt_neox")
    inp = _inputs()
    scores = pd.DataFrame(dict(layer=[2, 0, 1, 2], head=[1, 3, 0, 0], score=[3., 2., 1., .5]))
    sets = A.topk_sets(scores, [1, 2], n_random=2, seed=0, all_heads=[(l, h) for l in range(L) for h in range(H)])
    assert [s.label for s in sets] == ["top1", "random1", "random1", "top2", "random2", "random2"]
    assert sets[3].heads == ((0, 3), (2, 1))
    assert sets == A.topk_sets(scores, [1, 2], n_random=2, seed=0,
                              all_heads=[(l, h) for l in range(L) for h in range(H)])
    df, _ = A.teacher_forced(m, spec, Tok, inp, sets)
    r = df[df.level == "readout"]
    assert len(r) == len(inp.readouts) * len(sets)
    t2 = r[r.set == "top2"]
    assert (t2.layer == -1).all() and (t2.n_ablated == 2).all() and set(t2.k_set) == {2}
    x = inp.readouts.iloc[0]
    cl = _brute(m, spec, inp.seqs[x.seq_idx], [], "zero")[x.pos]
    ab = _brute(m, spec, inp.seqs[x.seq_idx], [(0, 3), (2, 1)], "zero")[x.pos]
    row = t2[t2.readout_id == x.readout_id].iloc[0]
    assert abs(row.delta - ((ab[x.ctok] - ab[row.ntok]) - (cl[x.ctok] - cl[row.ntok])).item()) < 1e-4


def test_region_masks():
    m = A.region_masks(n_targets=19, prompt_len=8, n_bos=0, onset=3, period=2, repeats=True)
    t = np.arange(1, 20)
    assert t[m[0]].tolist() == [5, 6, 7]                   # second half of the prompt minus its first token
    assert t[m[1]].tolist() == [8, 9, 10]                  # generated, before the onset
    assert t[m[2]].tolist() == list(range(13, 20))         # second full cycle onward
    assert t[m[3]].tolist() == list(range(8, 20))
    m2 = A.region_masks(19, 8, 0, -1, 0, False)
    assert not m2[2].any() and (m2[1] == m2[3]).all()


@pytest.mark.parametrize("fam", ["gpt_neox", "llama"])
def test_compute_mean_z(fam):
    m, spec = tiny(fam)
    seqs = _seqs(3)
    mz = A.compute_mean_z(m, spec, Tok, seqs, batch_size=2)
    o = get_module(m, spec.paths["o_proj"].format(i=2))
    zs = []
    h = o.register_forward_pre_hook(lambda mod, a: zs.append(a[0][0]))
    try:
        with torch.no_grad():
            for s in seqs:
                m(torch.tensor([s]))
    finally:
        h.remove()
    torch.testing.assert_close(mz[2], torch.cat(zs).mean(0), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("fam", ["gpt_neox", "olmo2"])
def test_generate_ablated_matches_core_hooks(fam):
    m, spec = tiny(fam)
    prompts = _seqs(4, (4, 6, 7))
    res = A.generate_ablated(m, spec, Tok, prompts, [(1, 2), (2, 0)], max_new_tokens=12, batch_size=2)
    from contextlib import ExitStack
    with ExitStack() as st:
        st.enter_context(core_ablate(m, spec, 1, [2], D // H))
        st.enter_context(core_ablate(m, spec, 2, [0], D // H))
        ref = dict(generate(m, Tok, prompts, 12, Decoding(), batch_size=2))
    for i, r in enumerate(res):
        assert r["gen"] == ref[i]["gen"]
        assert r["time"] == (r["onset"] if r["repeats"] else 12) and r["event"] == int(r["repeats"])
    clean = A.generate_ablated(m, spec, Tok, prompts, [], max_new_tokens=12, batch_size=2)
    ref0 = dict(generate(m, Tok, prompts, 12, Decoding(), batch_size=2))
    assert [c["gen"] for c in clean] == [ref0[i]["gen"] for i in range(3)]


# ---------------------------------------------------------------- launcher
def test_tasks_plan():
    exp = dict(name="p3test", behavior=dict(exp="development", len=256, n=1000),
               blocks=[dict(name="tf", kind="ablate", models={"pythia-70m": ["step0", "step143000"]},
                            modes=["zero", "mean"], layer_chunk=4),
                       dict(name="sets", kind="topk", models={"pythia-70m": "final"}, modes=["zero"],
                            ks=[1, 2, 4], n_random=2),
                       dict(name="o2", kind="ablate", models={"olmo2-0425-1b": ["main"]}, modes=["freeze_rms"],
                            dtypes=["float32"], layer_chunk=8)])
    ts = A.tasks(exp)
    tf = [t for t in ts if t["kind"] == "ablate" and t["model"] == "pythia-70m"]
    assert len(tf) == 2 * 2 * 2                                     # 2 revs x 2 modes x (6 layers / 4)
    assert sorted({tuple(t["layers"]) for t in tf}) == [(0, 4), (4, 6)]
    assert {t["dtype"] for t in tf if t["rev"] == "step0"} == {"float32"}          # run_sweep._dtype_for
    assert {t["dtype"] for t in tf if t["rev"] == "step143000"} == {"float16"}
    o2 = [t for t in ts if t["model"] == "olmo2-0425-1b"]
    assert len(o2) == 2 and o2[0]["mode"] == "freeze_rms" and o2[0]["dtype"] == "float32"
    for t in ts:
        assert {"kind", "model", "rev", "dtype", "layers", "mode", "cost", "out", "task_id"} <= set(t)
        assert t["cost"] > 0
        json.dumps(t)
    assert len({t["out"] for t in ts}) == len(ts)
    assert any(t["out"].endswith("topk-sets") for t in ts)
    for t in ts:   # results/ablation/ only holds single-head tables
        assert ("/results/ablation/" in t["out"]) == (t["kind"] == "ablate")
    bad = dict(exp, blocks=[dict(name="x", kind="ablate", models={"pythia-70m": ["step0"]}, modes=["freeze_rms"])])
    with pytest.raises(ValueError):
        A.tasks(bad)


# ---------------------------------------------------------------- head sets
ALLH = [(l, h) for l in range(L) for h in range(H)]


def test_layer_matched_heads():
    tgt = ((0, 1), (2, 0), (2, 3))
    for r in range(5):
        pick = A.layer_matched_heads(tgt, ALLH, np.random.default_rng([0, 3, r, A.LM_STREAM]))
        assert len(pick) == 3 and len(set(pick)) == 3 and pick == tuple(sorted(pick))
        assert sorted(l for l, _ in pick) == [0, 2, 2]               # same layer histogram
        assert not set(pick) & set(tgt)                               # non-target heads when available
    assert A.layer_matched_heads(tgt, ALLH, np.random.default_rng(1)) == \
        A.layer_matched_heads(tgt, ALLH, np.random.default_rng(1))
    # 3 of the 4 heads of layer 1 are targets: 1 non-target + 2 drawn back from the targets
    big = ((1, 0), (1, 1), (1, 2))
    pick = A.layer_matched_heads(big, ALLH, np.random.default_rng(0))
    assert sorted(l for l, _ in pick) == [1, 1, 1] and (1, 3) in pick and len(set(pick)) == 3
    with pytest.raises(AssertionError):
        A.layer_matched_heads(((0, 0),), [(1, 0)], np.random.default_rng(0))


def test_topk_sets_layer_matched():
    scores = pd.DataFrame(dict(layer=[2, 0, 2, 1], head=[1, 3, 0, 0], score=[3., 2., 1., .5]))
    old = A.topk_sets(scores, [1, 3], n_random=2, seed=0, all_heads=ALLH)
    new = A.topk_sets(scores, [1, 3], n_random=2, seed=0, all_heads=ALLH, n_random_lm=2)
    assert [s for s in new if not s.label.startswith("random_lm")] == old   # existing sets unchanged
    lm = [s for s in new if s.label == "random_lm3"]
    assert len(lm) == 2 and [s.meta["rep"] for s in lm] == [0, 1] and {s.meta["k_set"] for s in lm} == {3}
    for s in lm:
        assert sorted(l for l, _ in s.heads) == [0, 2, 2]               # top3 = (0,3), (2,0), (2,1)
        assert json.loads(s.meta["heads"]) == [list(x) for x in s.heads]
    assert [s.label for s in new][:4] == ["top1", "random1", "random1", "random_lm1"]


@pytest.mark.parametrize("fam", ["gpt_neox", "olmo2"])
def test_heldout_nll_matches_brute_force(fam):
    m, spec = tiny(fam)
    srcs = {"a": _seqs(5, (6, 11, 20)), "b": _seqs(6, (4, 9))}
    sets = [A.Mask("none", (), dict(rep=0, k_set=0, heads="[]")),
            A.Mask("x", ((1, 2), (2, 0)), dict(rep=0, k_set=2, heads="[[1, 2], [2, 0]]"))]
    mz = torch.randn(L, D) * 0.5
    for mode in ("zero", "mean"):
        df = A.heldout_nll(m, spec, Tok, srcs, sets, mode=mode, mean_z=mz if mode == "mean" else None, early=5,
                           batch_size=2)
        assert len(df) == len(sets) * 5 and set(df.source) == {"a", "b"}
        for s in sets:
            for src, seqs in srcs.items():
                for i, seq in enumerate(seqs):
                    lg = _brute(m, spec, seq, list(s.heads), mode, mz if mode == "mean" else None)
                    nl = -torch.log_softmax(lg[:-1], -1).gather(-1, torch.tensor(seq[1:])[:, None])[:, 0]
                    row = df[(df.set == s.label) & (df.source == src) & (df.doc == i)].iloc[0]
                    assert row.n_tok == len(seq) - 1 and row.n_early == min(len(seq) - 1, 4)
                    assert abs(row.nll_sum - nl.sum().item()) < 1e-3
                    assert abs(row.nll_early - nl[:4].sum().item()) < 1e-3   # targets at positions 1..4 (< 5)
        x = df[df.set == "x"].nll_sum.to_numpy()
        assert not np.allclose(x, df[df.set == "none"].nll_sum.to_numpy())


def test_heldout_seqs(tmp_path, monkeypatch):
    docs = pd.DataFrame(dict(doc_id=[3, 5, 8], text=["a " * 40, "b " * 5, "c " * 60]))
    monkeypatch.setattr(A, "DATA", tmp_path)
    (tmp_path / "prompts").mkdir()
    docs.to_parquet(tmp_path / A.HELDOUT)
    pool = pd.DataFrame(dict(prompt_id=range(30), text32=["x y"] * 30, text64=["x y z w"] * 30, pool_rank=range(30)))
    pool.to_parquet(tmp_path / "pool.parquet")

    class WTok:                                   # one token per word
        bos_token_id = None

        def __call__(self, s, add_special_tokens=False):
            return {"input_ids": [ord(w[0]) for w in s.split()]}

    spec = ModelSpec(key="t", hf_id="none", family="gpt_neox", tokens_per_step=1, pad_token_id=1)
    task = dict(behavior=dict(n=10), pool=str(tmp_path / "pool.parquet"),
                params=dict(ppl=dict(test_len=20, n_test=5, pool_offset=2000, n_pool=4)))
    with pytest.raises(AssertionError):            # pool too small for ranks 2000..2003
        A.heldout_seqs(task, spec, WTok())
    pool = pd.DataFrame(dict(prompt_id=range(2100), text32=["x y"] * 2100, text64=["x y z w"] * 2100,
                             pool_rank=range(2100)))
    pool.to_parquet(tmp_path / "pool.parquet")
    src, info = A.heldout_seqs(task, spec, WTok())
    assert info["ppl_test_doc_ids"] == [3, 8] and [len(s) for s in src["test512"]] == [20, 20]
    assert len(src["pool64"]) == 4 and info["ppl_pool_ranks"] == [2000, 2004]
    task["params"]["ppl"]["pool_offset"] = 1200                     # overlaps behaviour / mean-reference ranks
    with pytest.raises(AssertionError):
        A.heldout_seqs(task, spec, WTok())


def test_save_gen_keeps_generated_ids():
    from repetition.ablate import GEN_COLUMNS, Mask, _finish, _gen_frame
    m, spec = tiny("gpt_neox")
    items = [(i, i, "raw32", s) for i, s in enumerate(_seqs())]
    s = Mask("top1", ((0, 1),), dict(rep=0, k_set=1, heads="[[0, 1]]"))
    g = dict(max_new_tokens=12, batch_size=4)
    a = _gen_frame(spec, m, Tok(), items, s, "zero", None, g)
    b = _gen_frame(spec, m, Tok(), items, s, "zero", None, dict(g, save_gen=True))
    assert "gen_ids" not in a and [len(x) for x in b.gen_ids] == b.gen_len.tolist()
    assert a.equals(b.drop(columns="gen_ids"))


def test_heads_config_plans_unique_dirs():
    from repetition.run_analysis import plan
    from repetition.run_sweep import _exp
    ts = plan(_exp("heads"))
    assert len({t["out"] for t in ts}) == len(ts) and {t["kind"] for t in ts} == {"ablate", "topk"}
    assert all(t["dtype"] == "float32" for t in ts)
