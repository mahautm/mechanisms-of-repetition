"""CPU tests for repetition/run_analysis.py and repetition/attribution/dla_sweep.py."""
import json
import os
import sys
import types
import zlib

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import AutoModelForCausalLM, GPTNeoXConfig

import repetition.run_sweep as rs
from repetition import run_analysis as RA
from repetition.attribution import dla_sweep as DS
from repetition.core.arch import ModelSpec
from repetition.core.detect import describe_loop, detect, paper_repeats
from repetition.core.io import is_done, mark_done, write_jsonl_gz
from repetition.stats import split_ab

D, H, L, V = 32, 4, 2, 97


# ------------------------------------------------------------------------------------------------- planning
def test_plans_and_sharding():
    for e in ("heads", "attribution", "attention"):
        ts = RA.plan(rs._exp(e))
        assert [t["task_id"] for t in ts] == list(range(len(ts))) and len({t["out"] for t in ts}) == len(ts)
        assert all(t["cost"] > 0 and t["kind"] in RA.KINDS for t in ts)
        assert json.dumps(ts) == json.dumps(RA.plan(rs._exp(e)))          # deterministic, JSON-serialisable
        for k in (1, 3, 7):
            own = rs.shard_of(ts, k)
            assert set(own) == {t["task_id"] for t in ts} and set(own.values()) <= set(range(k))
            load = np.zeros(k)
            for t in ts:
                load[own[t["task_id"]]] += t["cost"]
            assert load.max() <= load.mean() + max(t["cost"] for t in ts) + 1e-9
    assert {t["kind"] for t in RA.plan(rs._exp("heads"), only=["ablate_sets"])} == {"topk"}
    with pytest.raises(AssertionError, match="unknown analysis"):
        RA.plan(dict(name="x", analyses={"nope": {}}, blocks=[]))


def _fake_module(monkeypatch, tmp_path, fail_ids=()):
    mod = types.ModuleType("repetition._fake_analysis")
    ran = []

    def tasks(exp):
        return [dict(kind="fake", model="m", revision=f"r{i}", cost=float(i + 1), out=str(tmp_path / exp["sub"] / str(i)))
                for i in range(exp["n"])]

    def run(t):
        ran.append(t["revision"])
        if t["revision"] in fail_ids:
            raise RuntimeError("boom")
        os.makedirs(t["out"], exist_ok=True)
        mark_done(t["out"])

    mod.tasks, mod.run = tasks, run
    monkeypatch.setitem(sys.modules, "repetition._fake_analysis", mod)
    monkeypatch.setitem(RA.ANALYSES, "fake", ("repetition._fake_analysis", "tasks"))
    monkeypatch.setitem(RA.KINDS, "fake", "repetition._fake_analysis")
    return ran


def test_run_dispatch_skip_and_failures(monkeypatch, tmp_path, capsys):
    ran = _fake_module(monkeypatch, tmp_path, fail_ids=("r1",))
    exp = dict(name="e", n=2, sub="base", analyses={"fake": {}, "fake2": None})
    monkeypatch.setitem(RA.ANALYSES, "fake2", ("repetition._fake_analysis", "tasks"))
    with pytest.raises(AssertionError, match="same directory"):    # two analyses writing the same dirs
        RA.plan(exp)
    exp["analyses"] = {"fake": {}, "fake2": {"sub": "other", "n": 3}}
    ts = RA.plan(exp)
    assert len(ts) == 5 and [t["task_id"] for t in ts] == list(range(5))
    assert {t["analysis"] for t in ts} == {"fake", "fake2"}
    with pytest.raises(SystemExit) as e:          # r1 fails in both analyses -> exit 1, the others still run
        RA.run(ts, "0/1")
    assert e.value.code == 1
    assert sorted(ran) == ["r0", "r0", "r1", "r1", "r2"]
    assert sum(is_done(t["out"]) for t in ts) == 3
    ran.clear()
    with pytest.raises(SystemExit):
        RA.run(ts, "0/1")
    assert sorted(ran) == ["r1", "r1"]            # finished tasks are skipped
    out = capsys.readouterr().out
    assert "skip (done)" in out and "FAILED" in out


# ------------------------------------------------------------------------------------------------- dla end to end
class WordTok:
    """Deterministic word-level tokenizer over the tiny vocab (2..V-1); pad 1, eos 0."""
    pad_token_id, eos_token_id, bos_token_id = 1, 0, None

    def __call__(self, s, add_special_tokens=False):
        return {"input_ids": [2 + zlib.crc32(w.encode()) % (V - 2) for w in s.split()]}


def _tiny():
    cfg = GPTNeoXConfig(hidden_size=D, num_attention_heads=H, num_hidden_layers=L, vocab_size=V, intermediate_size=64,
                        max_position_embeddings=256, eos_token_id=0, pad_token_id=1)
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n or n.endswith(".bias"):
                p.add_(0.3 * torch.randn_like(p))
    spec = ModelSpec(key="tiny", hf_id="none", family="gpt_neox", tokens_per_step=1, pad_token_id=1,
                     expect=dict(n_layers=L, n_heads=H))
    return m, spec


N_PROMPTS = 8


def _pool():
    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in range(300)]
    rows = []
    for i in range(N_PROMPTS):
        t = list(rng.choice(words, 12))
        rows.append(dict(prompt_id=1000 + i, text32=" ".join(t[:6]), text64=" ".join(t), pool_rank=i))
    return pd.DataFrame(rows)


def _gen(rng, repeat: bool):
    pre = list(rng.integers(2, V, 5))
    if repeat:
        cyc = list(rng.choice(np.arange(2, V), 3, replace=False))
        return [int(x) for x in pre + cyc * 6]
    return [int(x) for x in rng.permutation(np.arange(2, V))[:20]]


def _write_run(data, rev, repeating: set, pool, tok):
    """Stored behaviour rows in run_sweep's format (rows.jsonl.gz + _DONE.json)."""
    from repetition.core.detect import detect_single
    from repetition.core.prompts import condition_ids
    rng = np.random.default_rng(zlib.crc32(rev.encode()))
    rows = []
    for cond in ("raw32", "raw64", "icl"):
        ids = condition_ids(tok, pool, cond)
        for j, pid in enumerate(pool.prompt_id):
            g = _gen(rng, (int(pid), cond) in repeating)
            lp = detect(g)
            rows.append(dict(prompt_id=int(pid), pool_rank=j, cond=cond, prompt_len=len(ids[j]), **lp.row(),
                             cycle=lp.cycle, **detect_single(g), gen=g, eos_pos=-1, batch_n=len(pool),
                             entropy=[0.0] * len(g), margin=[1.0] * len(g)))
    d = data / "results" / "behavior" / "beh" / "tiny" / rev / "float32-L23-N8-B4-mp" / "greedy"
    write_jsonl_gz(d / "rows.jsonl.gz", rows)
    mark_done(d, rows=len(rows), model="tiny", revision=rev, rev_sha=f"sha-{rev}", dtype="float32",
              task=dict(exp="beh", pool="prompts/pool.parquet", n=N_PROMPTS))
    return dict(dir=str(d), dtype="float32", n=N_PROMPTS, pool="prompts/pool.parquet",
                conditions=["raw32", "raw64", "icl"], behavior="beh")


@pytest.fixture(scope="module")
def dla_world(tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    mp = pytest.MonkeyPatch()
    mp.setattr(rs, "DATA", data)
    tok, pool = WordTok(), _pool()
    (data / "prompts").mkdir()
    pool.to_parquet(data / "prompts" / "pool.parquet")
    pids = list(pool.prompt_id)
    rep = {"r0": {(p, c) for p in pids[:5] for c in ("raw32", "raw64")},
           "r1": {(p, c) for p in pids[3:] for c in ("raw32",)}}
    src = {r: _write_run(data, r, rep[r], pool, tok) for r in rep}
    m, spec = _tiny()
    settings = {**DS.DEFAULTS, "direct": True, "batch_size": 3, "chunk_readouts": 7, "drop_cols": ["de_ctok"]}
    outs = {}
    for mode, s_rev in (("none", "r1"), ("final", "r1"), ("step0", "r0"), ("intersection", "r1")):
        task = dict(kind="dla", exp="t", model="tiny", revision="r1", dtype="float32", fixed_seq=mode,
                    source=dict(revision=s_rev, **src[s_rev]), settings=settings,
                    compare=[dict(revision=r, **src[r]) for r in ("r0", "r1")] if mode == "intersection" else [],
                    out=str(DS.out_dir("t", "tiny", "r1", "float32", mode)), cost=1.0)
        meta = dict(model="tiny", revision="r1", step=1, rev_sha="sha-r1", dtype="float32", vocab=V)
        DS.run_task(task, m, tok, meta, spec)
        outs[mode] = task
    yield dict(data=data, outs=outs, rep=rep, pids=pids, model=m, spec=spec)
    mp.undo()


def test_dla_sweep_end_to_end(dla_world):
    outs, rep = dla_world["outs"], dla_world["rep"]
    need = ["prompt_id", "split", "condition", "k", "component", "layer", "head", "ld", "dla_ctok", "dla_ntok",
            "total_ld", "margin", "argmax_mismatch", "fixed_seq", "model", "revision"]
    for mode in ("none", "final", "step0", "intersection"):
        out = outs[mode]["out"]
        assert is_done(out)
        df = pd.read_parquet(f"{out}/dla.parquet")
        assert set(need) <= set(df.columns) and "de_ctok" not in df.columns and "de_ld" in df.columns
        assert df.ld.dtype == np.float32 and df.argmax_mismatch.dtype == bool
        assert (df.fixed_seq == mode).all()
        # additivity: sum of component LD == total_ld == the real margin
        g = df.groupby("readout_id").agg(s=("ld", "sum"), t=("total_ld", "first"), m=("margin", "first"))
        np.testing.assert_allclose(g.s, g.m, atol=1e-4)
        np.testing.assert_allclose(g.t, g.m, atol=1e-4)
        # split = stats.split_ab(seed 42)
        sp = df.drop_duplicates("prompt_id")
        assert (sp.split.to_numpy() == split_ab(sp.prompt_id.to_numpy(), 42)).all()
        # components per readout: embed + L*(H + bias + mlp) + final-norm bias
        assert (df.groupby("readout_id").size() == 1 + L * (H + 2) + 1).all()
        ro = pd.read_parquet(f"{out}/readouts.parquet")
        assert len(ro) == df.readout_id.nunique() and ro.readout_id.is_unique
        sk = pd.read_parquet(f"{out}/skipped.parquet")
        assert "reason" in sk.columns
        nat = ro[ro.condition == "natural"]
        pairs = set(zip(nat.prompt_id, nat["cond"]))
        if mode in ("none", "final"):
            assert pairs == rep["r1"]
        elif mode == "step0":
            assert pairs == rep["r0"]
            assert set(ro.condition) == set(DS.DEFAULTS["fixed_conditions"])      # no icl in fixed modes
        else:
            assert pairs == rep["r0"] & rep["r1"]
        if mode == "none":
            assert {"icl", "cycle_icl", "nocycle", "null"} <= set(ro.condition)
            assert set(ro[ro.condition == "icl"].prompt_id) == set(dla_world["pids"])
        done = json.load(open(f"{out}/_DONE.json"))
        assert done["readouts"] == len(ro) and done["source_revision"] == outs[mode]["source"]["revision"]
    # the step0 sequences are the r0 generations teacher-forced into r1: positions/targets differ from 'none'
    a = pd.read_parquet(f"{outs['step0']['out']}/readouts.parquet")
    assert set(a.prompt_id) != set(pd.read_parquet(f"{outs['none']['out']}/readouts.parquet").query(
        "condition == 'natural'").prompt_id)


def test_missing_source_raises(dla_world, tmp_path):
    t = dict(dla_world["outs"]["none"], out=str(tmp_path / "x"),
             source=dict(dla_world["outs"]["none"]["source"], dir=str(tmp_path / "nope")))
    with pytest.raises(FileNotFoundError, match="not finished"):
        DS.run_task(t, dla_world["model"], WordTok(), dict(vocab=V), dla_world["spec"])


def test_repeating_pairs_matches_detector():
    rng = np.random.default_rng(3)
    rows = [dict(prompt_id=i, cond="raw32", gen=_gen(rng, i % 2 == 0)) for i in range(10)]
    rows.append(dict(prompt_id=99, cond="raw32", gen=[5, 6, 7] * 4 + [0] + [9] * 10))   # loop survives EOS cut
    got = DS.repeating_pairs(rows, 0, ["raw32"])
    want = {(r["prompt_id"], "raw32") for r in rows
            if paper_repeats(r["gen"][: r["gen"].index(0)] if 0 in r["gen"] else r["gen"])}
    assert got == want and (99, "raw32") in got and all((i, "raw32") in got for i in range(0, 10, 2))
    assert describe_loop([5, 6, 7] * 4)[0] == 3
