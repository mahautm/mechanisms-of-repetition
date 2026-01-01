"""CPU tests for repetition/attention.py (attention focus M5, head-type scores S7) on tiny random float32 models."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_ablate import tiny  # noqa: E402

import repetition.run_sweep as rs  # noqa: E402
from repetition import attention as A  # noqa: E402
from repetition import run_analysis as RA  # noqa: E402
from repetition.core.detect import detect  # noqa: E402
from repetition.core.io import is_done, mark_done, write_jsonl_gz  # noqa: E402

V = 97
VOCAB = (["<eos>", "<pad>", "\n", ".", ",", " the", " of", " and", " a", "ory", "'s", " 1990", "  ", " (", '."',
          " is", " in"] + [f" w{i}" for i in range(V)])[:V]


class Tok:
    """Explicit-vocabulary tokenizer: texts are '|'-joined token strings."""
    pad_token_id, eos_token_id, bos_token_id = 1, 0, None
    all_special_ids = [0, 1]
    vocab_size = V
    _idx = {s: i for i, s in enumerate(VOCAB)}

    def __len__(self):
        return V

    def __call__(self, s, add_special_tokens=False):
        return {"input_ids": [self._idx[w] for w in s.split("|") if w]}

    def decode(self, ids):
        return "".join(VOCAB[i] for i in ids)


# ------------------------------------------------------------------------------------------- token classes
def test_classify_string():
    c = A.C_IDX
    assert A.classify_string("\n") == c["newline"] and A.classify_string(".\n") == c["newline"]
    assert A.classify_string("  ") == c["ws"]
    assert A.classify_string(" 1990") == c["number"] and A.classify_string("3.5") == c["number"]
    assert A.classify_string(".") == c["sent_end"] and A.classify_string('."') == c["sent_end"]
    assert A.classify_string("?)") == c["sent_end"]
    assert A.classify_string(",") == c["punct"] and A.classify_string(" (") == c["punct"]
    assert A.classify_string(" the") == A._FUNC_CAND and A.classify_string("The") == A._FUNC_CAND
    assert A.classify_string(" cat") == c["content"] and A.classify_string("ory") == c["content"]
    assert A.classify_string("'s") == A._CLITIC
    assert A.classify_string("\ufffd") == c["other"] and A.classify_string("") == c["other"]


def test_seq_classes_resolves_function_words_in_context():
    base, lead = A.token_class_table(Tok(), V)
    assert base[0] == A.C_IDX["other"] and base[1] == A.C_IDX["other"]       # special tokens
    t = Tok()._idx
    ids = [t[" the"], t[" w3"], t[" the"], t["ory"], t["'s"], t[" of"], t["."], t[" a"]]
    cls = A.seq_classes(ids, base, lead)
    names = [A.CLASSES[k] for k in cls]
    # ' the' + ' w3': function; ' the' + 'ory' (= 'theory'): content, as is the continuation piece; clitic: function
    assert names == ["function", "content", "content", "content", "function", "function", "sent_end", "function"]


# ------------------------------------------------------------------------------------------- query sets
def _item(prompt, gen, cond="raw64", icl_src=None):
    rows = [dict(prompt_id=7, cond=cond, prompt_len=len(prompt), gen=gen)]
    items, sk = A.focus_items(rows, {(7, cond): prompt}, eos_id=0, conds=[cond], icl_src=icl_src or {})
    assert not sk
    return items[0]


def test_query_sets_natural_loop():
    prompt = [5, 20, 21, 22]
    gen = [30, 31, 32, 40, 41, 42, 40, 41, 42, 40, 41, 42]            # pre 3 tokens, loop period 3 from onset 3
    it = _item(prompt, gen)
    assert it["rep"] and it["period"] == 3 and it["onset"] == 3
    qm, src = A.query_sets(it)
    Lp, ids = len(prompt), it["ids"]
    gen_q = np.where(qm[0])[0]
    assert gen_q.tolist() == list(range(Lp - 1, len(ids) - 1))
    assert np.where(qm[1])[0].tolist() == [Lp - 1 + g for g in range(3)]     # predicts gen[0..2]
    loop_q = np.where(qm[2])[0]
    # exact earlier copy on the current and the predicted token: g >= onset + period + 1 here (at g = onset + period
    # the current token's counterpart one period back is the last pre-loop token, which differs by construction)
    assert loop_q.tolist() == [Lp - 1 + g for g in range(7, len(gen))]
    for q in loop_q:
        assert ids[src[q]] == ids[q + 1] and ids[src[q] - 1] == ids[q] and src[q] == q + 1 - 3
    assert (src[~qm[2]] == -1).all()


def test_query_sets_icl_copy_from_prompt_and_criterion():
    P = [20, 21, 22, 23]
    gen = P * 4
    it = _item(P + P, gen, cond="icl", icl_src={7: P})
    assert it["rep"] and it["rep_any"]
    qm, src = A.query_sets(it)
    assert qm[2].sum() == len(gen)                  # every prediction has its earlier copy (first ones in the prompt)
    # a loop that is not the prompt: rep_any but not rep
    it2 = _item(P + P, [9, 9, 30, 31, 30, 31, 30, 31], cond="icl", icl_src={7: P})
    assert it2["rep_any"] and not it2["rep"]


def test_eos_cut_and_skips():
    rows = [dict(prompt_id=1, cond="raw64", prompt_len=3, gen=[5, 6, 0, 7]),
            dict(prompt_id=2, cond="raw64", prompt_len=4, gen=[5]),
            dict(prompt_id=3, cond="raw64", prompt_len=2, gen=[0, 5]),
            dict(prompt_id=1, cond="raw32", prompt_len=3, gen=[5])]
    prompts = {(1, "raw64"): [2, 3, 4], (2, "raw64"): [2, 3, 4], (3, "raw64"): [2, 3]}
    items, sk = A.focus_items(rows, prompts, eos_id=0, conds=["raw64"], icl_src={})
    assert len(items) == 1 and items[0]["ids"] == [2, 3, 4, 5, 6]
    assert sorted(s["reason"] for s in sk) == ["empty_generation", "prompt_len"]


# ------------------------------------------------------------------------------------------- focus vs brute force
def _brute(model, it, base, lead):
    """Per-query reference from a single unpadded forward: {measure: [L, H] mean over each qset}."""
    att, _ = A.attentions(model, [it["ids"]], 1)
    ids = it["ids"]
    T, Lp = len(ids), it["Lp"]
    cls = A.seq_classes(ids, base, lead)
    qm, src = A.query_sets(it)
    L, H = len(att), att[0].shape[1]
    out = np.full((len(A.QSETS), L, H, len(A.MEASURES)), np.nan)
    for l in range(L):
        a = att[l][0].double().numpy()
        for s in range(len(A.QSETS)):
            qs = np.where(qm[s])[0]
            if not len(qs):
                continue
            acc = np.zeros((H, len(A.MEASURES)))
            for q in qs:
                r = a[:, q, :q + 1]
                v = np.zeros((H, len(A.MEASURES)))
                v[:, A.M_IDX["first"]] = r[:, 0]
                v[:, A.M_IDX["prompt"]] = r[:, 1:Lp].sum(-1)
                v[:, A.M_IDX["gen"]] = r[:, Lp:].sum(-1)
                for k in range(1, q + 1):
                    v[:, A.M_IDX[f"cls_{A.CLASSES[cls[k]]}"]] += r[:, k]
                v[:, A.M_IDX["self"]] = r[:, q]
                v[:, A.M_IDX["prev"]] = r[:, q - 1] if q >= 1 else 0
                if src[q] >= 0:
                    v[:, A.M_IDX["ind"]] = r[:, src[q]]
                    v[:, A.M_IDX["dup"]] = r[:, src[q] - 1]
                    p = it["period"]
                    v[:, A.M_IDX["prev_cyc"]] = sum(r[:, k] for k in range(max(1, src[q] - p + 1), src[q] + 1))
                    v[:, A.M_IDX["cur_cyc"]] = sum(r[:, k] for k in range(src[q] + 1, q + 1))
                v[:, A.M_IDX["ind_any"]] = sum(r[:, k] for k in range(1, q) if ids[k - 1] == ids[q])
                v[:, A.M_IDX["dup_any"]] = sum(r[:, k] for k in range(q) if ids[k] == ids[q])
                v[:, A.M_IDX["top1_w"]] = r.max(-1)
                for h in range(H):
                    k = int(r[h].argmax())
                    name = "first" if k == 0 else A.CLASSES[cls[k]]
                    v[h, A.M_IDX[f"top1_{name}"]] = 1
                acc += v
            out[s, l] = acc / len(qs)
            if A.QSETS[s] != "loop":
                out[s, l, :, [A.M_IDX[m] for m in A.LOOP_ONLY]] = np.nan
    return out


@pytest.mark.parametrize("fam", ["gpt_neox", "olmo2"])
def test_focus_batch_matches_brute_force_and_padding(fam):
    m, spec = tiny(fam)
    A.set_eager(m)
    base, lead = A.token_class_table(Tok(), V)
    t = Tok()._idx
    P = [t[" the"], t[" w3"], t[","], t[" of"], t["\n"], t[" w9"]]
    its = [_item([t[" w1"], t["."]] + P, [30, 31, 32, 40, 41, 42, 40, 41, 42, 40, 41, 42]),
           _item(P + P, P * 3, cond="icl", icl_src={7: P}),
           _item([t[" w5"], t[" a"], t["ory"]], [50, 51, 52, 53, 54])]
    vals = A.focus_batch(m, its, base, lead, 1)
    for i, it in enumerate(its):
        ref = _brute(m, it, base, lead)
        np.testing.assert_allclose(vals[i], ref, atol=2e-5, equal_nan=True)
        single = A.focus_batch(m, [it], base, lead, 1)
        np.testing.assert_allclose(vals[i], single[0], atol=2e-5, equal_nan=True)      # right padding is inert
    # mass conservation: first + sum cls_* = 1 and top1 class fractions sum to 1, wherever defined
    cls_cols = [A.M_IDX[f"cls_{c}"] for c in A.CLASSES]
    s = vals[..., A.M_IDX["first"]] + vals[..., cls_cols].sum(-1)
    ok = np.isfinite(s)
    np.testing.assert_allclose(s[ok], 1, atol=1e-5)
    np.testing.assert_allclose(vals[..., A.M_IDX["prompt"]][ok] + vals[..., A.M_IDX["gen"]][ok] +
                               vals[..., A.M_IDX["first"]][ok], 1, atol=1e-5)
    top = vals[..., [A.M_IDX[f"top1_{c}"] for c in ("first",) + A.CLASSES]].sum(-1)
    np.testing.assert_allclose(top[ok], 1, atol=1e-6)
    lp = vals[:, A.QSETS.index("loop")]
    spans = lp[..., A.M_IDX["first"]] + lp[..., A.M_IDX["prev_cyc"]] + lp[..., A.M_IDX["cur_cyc"]]
    assert (spans[np.isfinite(spans)] <= 1 + 1e-5).all() and np.isfinite(spans[:2]).all()
    assert (lp[..., A.M_IDX["prev_cyc"]][:2] >= lp[..., A.M_IDX["ind"]][:2] - 1e-6).all()   # ind key is in the span
    assert np.isnan(vals[:, [0, 1]][..., [A.M_IDX[m] for m in A.LOOP_ONLY]]).all()
    assert np.isnan(vals[2, 1]).all() and np.isnan(vals[2, 2]).all()        # no loop: no pre / loop qsets


def test_run_focus_items_order_and_tables():
    m, spec = tiny("gpt_neox")
    A.set_eager(m)
    base, lead = A.token_class_table(Tok(), V)
    rng = np.random.default_rng(0)
    its = [_item(list(rng.integers(2, V, 3 + i % 4)), list(rng.integers(2, V, 5 + 3 * i))) for i in range(7)]
    for j, it in enumerate(its):
        it["prompt_id"] = 100 + j
    v1 = A.run_focus_items(m, its, base, lead, 1, batch_size=3)
    v2 = np.concatenate([A.focus_batch(m, [it], base, lead, 1) for it in its])
    np.testing.assert_allclose(v1, v2, atol=2e-5, equal_nan=True)
    df, pr = A.focus_tables(its, v1, base, lead)
    L, H = 3, 4
    assert len(df) == len(pr) * L * H
    assert list(df.columns[:5]) == ["prompt_id", "cond", "qset", "layer", "head"]
    assert df.groupby(["prompt_id", "cond", "qset"], observed=True).size().eq(L * H).all()
    row = df[(df.prompt_id == 103) & (df.qset == "gen") & (df.layer == 2) & (df["head"] == 1)].iloc[0]
    np.testing.assert_allclose(row[list(A.MEASURES)].to_numpy(float), v1[3, 0, 2, 1], atol=1e-6, equal_nan=True)
    comp = pr[[f"comp_{c}" for c in A.CLASSES]].to_numpy()
    np.testing.assert_allclose(comp.sum(1), 1, atol=1e-9)
    assert set(pr.split) <= {"A", "B"}


# ------------------------------------------------------------------------------------------- bootstrap summaries
def test_summarize_block_constant_and_ratio():
    n, L, H = 30, 2, 3
    Vv = np.zeros((n, L, H, 2))
    Vv[..., 0] = 0.25                                     # constant: CI collapses on the mean
    Vv[..., 1] = np.random.default_rng(0).random((n, L, H))
    comp = np.full((n, len(A.CLASSES)), 0.5)
    d = A.summarize_block(Vv, comp, ["cls_newline", "other_m"], 200, 0, 0.05)
    c = d[d.measure == "cls_newline"]
    assert len(c) == L * H + L + 1
    np.testing.assert_allclose(c[["mean", "lo", "hi"]].to_numpy(), 0.25, atol=1e-6)
    r = d[d.measure == "ratio_newline"]
    np.testing.assert_allclose(r["mean"], 0.5, atol=1e-6)
    o = d[(d.measure == "other_m")]
    allh = o[(o.layer == -1) & (o["head"] == -1)].iloc[0]
    np.testing.assert_allclose(allh["mean"], Vv[..., 1].mean(), atol=1e-6)
    lay = o[(o.layer == 1) & (o["head"] == -1)].iloc[0]
    np.testing.assert_allclose(lay["mean"], Vv[:, 1, :, 1].mean(), atol=1e-6)
    assert (o.lo <= o["mean"] + 1e-7).all() and (o["mean"] <= o.hi + 1e-7).all()
    assert (d.n == n).all()


def test_boot_means_matches_explicit_resampling():
    X = np.random.default_rng(1).random((12, 3))
    pt, bt = A.boot_means(X, 5, 3)
    rng = np.random.default_rng(3)
    idx = rng.integers(0, 12, size=(5, 12))
    np.testing.assert_allclose(bt, X[idx].mean(1), atol=1e-6)
    np.testing.assert_allclose(pt, X.mean(0))


# ------------------------------------------------------------------------------------------- head-type scores
def test_score_specs_and_head_scores_brute_force():
    m, _ = tiny("olmo2")
    A.set_eager(m)
    seqs = A.random_repeated(3, 6, np.arange(2, V), 0)
    assert all(s[:6] == s[6:] for s in seqs)
    assert seqs == A.random_repeated(3, 6, np.arange(2, V), 0)          # seeded: identical at every revision
    specs = [A.score_specs("rand", 12, 6)] * 3
    nat = [list(range(5, 14))]
    specs_n = [A.score_specs("nat_raw64", 9)]
    allseq, allspec = seqs + nat, specs + specs_n
    out = A.run_head_seqs(m, allseq, allspec, 1, batch_size=2)
    for i, (s, sp) in enumerate(zip(allseq, allspec)):
        att, _ = A.attentions(m, [s], 1)
        for l in range(len(att)):
            a = att[l][0].numpy()
            for j, sc in enumerate(A.SCORES):
                if sc not in sp:
                    assert np.isnan(out[i, l, :, j]).all()
                    continue
                q, k = sp[sc]
                np.testing.assert_allclose(out[i, l, :, j], a[:, q, k].mean(-1), atol=1e-6)
    q, k = A.score_specs("rand", 12, 6)["induction"]
    assert q.tolist() == list(range(6, 12)) and (q - k == 5).all()
    q, k = A.score_specs("rand", 12, 6)["prev_token"]
    assert q.tolist() == list(range(1, 6))                 # first (random) half only
    q, k = A.score_specs("nat_icl", 13, 6, 1)["duplicate"]
    assert q.tolist() == list(range(7, 13)) and (q - k == 6).all()


def test_induction_score_on_handmade_attention(monkeypatch):
    """A fake model whose every head attends exactly to q - T + 1: induction = 1, duplicate = 0."""
    T = 5

    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids, attention_mask, output_attentions, use_cache):
            B, n = input_ids.shape
            a = torch.zeros(B, 2, n, n)
            for q in range(n):
                a[:, :, q, q - T + 1 if q >= T else q] = 1
            return type("O", (), {"attentions": (a, a)})()

    seqs = A.random_repeated(2, T, np.arange(2, V), 0)
    out = A.run_head_seqs(Fake(), seqs, [A.score_specs("rand", 2 * T, T)] * 2, 1)
    np.testing.assert_allclose(out[..., A.SCORES.index("induction")], 1)
    np.testing.assert_allclose(out[..., A.SCORES.index("duplicate")], 0)


# ------------------------------------------------------------------------------------------- end to end
N_PROMPTS = 6


def _pool():
    rng = np.random.default_rng(0)
    words = VOCAB[2:]
    rows = []
    for i in range(N_PROMPTS):
        t = list(rng.choice(words, 12))
        rows.append(dict(prompt_id=500 + i, text32="|".join(t[:5]), text64="|".join(t), pool_rank=i))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    from repetition.core.prompts import condition_ids
    data = tmp_path_factory.mktemp("mor_attn")
    mp = pytest.MonkeyPatch()
    mp.setattr(rs, "DATA", data)
    mp.setattr(A, "DATA", data)
    tok, pool = Tok(), _pool()
    (data / "prompts").mkdir()
    pool.to_parquet(data / "prompts" / "pool.parquet")
    rng = np.random.default_rng(1)
    rows = []
    for cond in ("raw32", "raw64", "icl"):
        ids = condition_ids(tok, pool, cond)
        for j, pid in enumerate(pool.prompt_id):
            if cond == "icl" and j % 2 == 0:
                g = ids[j][:5] * 4                                            # copies the prompt
            elif j % 3 == 0:
                g = [int(x) for x in rng.integers(2, V, 4)] + [40, 41, 42] * 5    # natural loop
            else:
                g = [int(x) for x in rng.integers(2, V, 15)]
            if j == 5:
                g = g[:6] + [0] + g[6:]                                       # EOS: cut
            lp = detect(g)
            rows.append(dict(prompt_id=int(pid), pool_rank=j, cond=cond, prompt_len=len(ids[j]), **lp.row(),
                             cycle=lp.cycle, gen=g, eos_pos=-1))
    d = data / "results" / "behavior" / "beh" / "tiny" / "r1" / "float32-L20-N6-B4-mp" / "greedy"
    write_jsonl_gz(d / "rows.jsonl.gz", rows)
    mark_done(d, rows=len(rows), task=dict(exp="beh", n=N_PROMPTS))
    m, spec = tiny("gpt_neox")
    meta = dict(model="tiny", revision="r1", step=1, dtype="float32")
    ft = dict(kind="attn_focus", exp="t", model="tiny", rev="r1", step=1, dtype="float32",
              pool="prompts/pool.parquet", behavior=dict(dir=str(d)),
              params={**A.FOCUS_DEFAULTS, "n_boot": 50, "batch_size": 4}, out=str(data / "focus_out"))
    fi = A.run_focus(ft, m, tok, meta, spec)
    ht = dict(kind="head_types", exp="t", model="tiny", rev="r1", step=1, dtype="float32",
              pool="prompts/pool.parquet", params={**A.HEAD_DEFAULTS, "n_rand": 8, "rand_len": 6, "n_nat": 4,
                                                   "n_boot": 50}, out=str(data / "heads_out"))
    hi = A.run_heads(ht, m, tok, meta, spec)
    yield dict(data=data, ft=ft, ht=ht, fi=fi, hi=hi, m=m, spec=spec, tok=tok)
    mp.undo()


def test_focus_end_to_end(world):
    out = Path(world["ft"]["out"])
    assert is_done(out)
    df = pd.read_parquet(out / "focus.parquet")
    pr = pd.read_parquet(out / "prompts.parquet")
    sm = pd.read_parquet(out / "summary.parquet")
    assert set(df.cond) == {"raw64", "icl"} and set(df.model) == {"tiny"} and df["first"].dtype == np.float32
    assert len(df) == len(pr) * 3 * 4
    icl = pr[(pr.cond == "icl") & (pr.qset == "gen")]
    assert set(icl[icl.repeats].prompt_id) == {500, 502, 504}               # the prompt copies
    nat = pr[(pr.cond == "raw64") & (pr.qset == "gen")]
    assert set(nat[nat.repeats].prompt_id) == {500, 503}
    assert (icl.set_index("prompt_id").natural_repeats == nat.set_index("prompt_id").repeats).all()
    assert pr[pr.prompt_id == 505].gen_len.max() == 6                        # cut at EOS
    assert {"icl-raw64"} <= set(sm.cond) and {"all", "rep", "norep"} <= set(sm.sel)
    assert sm[sm.measure.str.startswith("ratio_")].shape[0] > 0
    g = sm[(sm.cond == "icl") & (sm.qset == "loop") & (sm.sel == "rep") & (sm.measure == "ind")]
    assert len(g) == 3 * 4 + 3 + 1 and (g.n == 3).all()
    done = json.load(open(out / "_DONE.json"))
    assert done["items"] == 12 and done["n_repeating"] == {"raw64": 2, "icl": 3}
    assert world["fi"]["rows"] == len(df)


def test_heads_end_to_end(world):
    out = Path(world["ht"]["out"])
    hs = pd.read_parquet(out / "heads_seq.parquet")
    h = pd.read_parquet(out / "heads.parquet")
    assert set(hs.set) == {"rand", "nat_raw64", "nat_icl"}
    assert len(hs) == (8 + 4 + 4) * 3 * 4
    assert hs[hs.set == "nat_raw64"].induction.isna().all() and hs[hs.set == "rand"].induction.notna().all()
    r = h[(h.set == "rand") & (h.score == "induction")]
    assert len(r) == 3 * 4 + 3 + 1 and (r.n == 8).all()
    assert set(h.score) == set(A.SCORES)


def test_run_skips_done(world, capsys):
    A.run(world["ft"], loader=lambda *a: pytest.fail("loaded a model for a finished task"))
    assert "skip (done)" in capsys.readouterr().out


def test_run_with_loader(world, tmp_path, monkeypatch):
    t = dict(world["ht"], out=str(tmp_path / "h2"))
    monkeypatch.setattr(A, "load_spec", lambda k: world["spec"])
    A.run(t, loader=lambda spec, rev, dt: (world["m"], world["tok"], dict(model="tiny")))
    assert is_done(t["out"])


# ------------------------------------------------------------------------------------------- planning
def test_plan_attention_exp():
    ts = RA.plan(rs._exp("attention"))
    kinds = {}
    for t in ts:
        kinds.setdefault(t["kind"], []).append(t)
        assert t["kind"] in RA.KINDS and t["dtype"] == "float32" and "/results/attention/attention/" in t["out"]
    assert len(kinds["attn_focus"]) == 10 and len(kinds["head_types"]) == 11
    assert all(t["behavior"]["exp"] == "development" for t in kinds["attn_focus"])
    assert not any("behavior" in t for t in kinds["head_types"])
    assert {t["rev"] for t in kinds["attn_focus"] if t["model"] == "pythia-1.4b"} == \
        {"step0", "step1000", "step10000", "step36000", "step143000"}
    assert {t["out"].rsplit("-", 1)[1] for t in ts} == {"focus", "heads"}
