"""Newline removal: prompt conditions, collection flags, paired analysis, CPU pipeline smoke."""
import json

import pandas as pd
import pytest
import torch

from repetition.core.prompts import (NONL, build_nonl_pool, condition_ids, icl_half_ids, load_pool, nonl_path,
                                  strip_newlines)

V = 130


class CharTok:
    """One token per character (newline -> id 12); pad 1, eos 0, no BOS."""
    pad_token_id, eos_token_id, bos_token_id = 1, 0, None

    def __call__(self, s, add_special_tokens=False):
        return {"input_ids": [ord(c) % (V - 2) + 2 for c in s]}


DOCS = ["Title line\nFirst sentence of the body text here.\n\nSecond paragraph goes on and on for a while longer.",
        "No newline anywhere in this document at all, it just keeps going with words and more words for padding.",
        "\n  Leading break. Then words words words words.\r\nWindows line end and a few more words to refill it."]


def _pool(docs=DOCS, k32=20, k64=40):
    rows = []
    for i, d in enumerate(docs):
        rows.append(dict(prompt_id=100 + i, text32=d[:k32].rstrip(), text64=d[:k64].rstrip(), pool_rank=i,
                         text_nonl=strip_newlines(d)))
    return pd.DataFrame(rows)


def test_strip_newlines():
    assert strip_newlines("a\nb") == "a b"
    assert strip_newlines("a  \n\n  b\r\nc") == "a b c"
    assert strip_newlines("\n\nlead") == "lead"
    assert strip_newlines("no breaks  here") == "no breaks  here"     # other whitespace untouched
    assert "\n" not in strip_newlines("x\u2028y\x0cz\x85w")


def test_conditions_length_matched_and_newline_free():
    tok, pool = CharTok(), _pool()
    c = {k: condition_ids(tok, pool, k) for k in ("raw64", "icl", "raw64_nonl", "icl_nonl")}
    nl_id = tok("\n")["input_ids"][0]
    for nl, orig in NONL.items():
        assert [len(x) for x in c[nl]] == [len(x) for x in c[orig]]          # token-for-token length match
        assert all(nl_id not in x for x in c[nl])
    assert c["raw64"][1] == c["raw64_nonl"][1] and c["icl"][1] == c["icl_nonl"][1]   # no newline -> identical
    assert c["raw64"][0] != c["raw64_nonl"][0] and c["icl"][0] != c["icl_nonl"][0]
    for h, ids in zip(icl_half_ids(tok, pool, "icl_nonl"), c["icl_nonl"]):  # icl_nonl = H + H
        assert ids == h + h
    assert icl_half_ids(tok, pool, "icl") == [tok(s)["input_ids"] for s in pool.text32]
    # the refill comes from the same document read without newlines
    assert c["raw64_nonl"][0] == tok(strip_newlines(DOCS[0]))["input_ids"][:len(c["raw64"][0])]


def test_nonl_needs_sidecar():
    pool = _pool().drop(columns="text_nonl")
    with pytest.raises(ValueError, match="sidecar"):
        condition_ids(CharTok(), pool, "icl_nonl")
    assert len(condition_ids(CharTok(), pool, "icl")) == 3              # originals unaffected


def test_load_pool_merges_sidecar(tmp_path):
    p = _pool()
    p.drop(columns="text_nonl").to_parquet(tmp_path / "minipile_pool.parquet")
    assert "text_nonl" not in load_pool(tmp_path / "minipile_pool.parquet", 3)
    p[["prompt_id", "text_nonl"]].iloc[::-1].to_parquet(nonl_path(tmp_path / "minipile_pool.parquet"))
    got = load_pool(tmp_path / "minipile_pool.parquet", 2, offset=1)
    assert list(got.prompt_id) == [101, 102] and list(got.text_nonl) == list(p.text_nonl[1:])


def test_build_nonl_pool(tmp_path, monkeypatch):
    import datasets
    p = _pool().drop(columns="text_nonl")
    p.prompt_id = [0, 1, 2]
    p.to_parquet(tmp_path / "minipile_pool.parquet")
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: [{"text": d} for d in DOCS])
    df = build_nonl_pool(tmp_path / "minipile_pool.parquet")
    assert list(df.text_nonl) == [strip_newlines(d) for d in DOCS]
    assert list(df.has_newline32) == [True, False, True]
    assert nonl_path(tmp_path / "minipile_pool.parquet").exists()


def test_paired_tests_numbers():
    from repetition.newline import paired_tests
    rows = []
    # 10 prompts; prompts 0-5 changed. natural: orig repeats on 0-5, nonl repeats on 0-1 (4 discordant, orig only)
    for pid in range(10):
        ch = int(pid < 6)
        for cond, rep in (("raw64", int(pid < 6)), ("raw64_nonl", int(pid < 2)),
                          ("icl", 0), ("icl_nonl", int(pid == 0))):
            rows.append(dict(model="m", revision="r", dtype="float32", decoding="greedy", step=1.0, tokens=1.0,
                             cond=cond, prompt_id=pid, repeats=rep, repeats_any=rep, prompt_len=8 + (pid == 5),
                             nonl_changed=ch))
    d = pd.DataFrame(rows)
    d.loc[(d.cond == "raw64_nonl") & (d.prompt_id == 5), "prompt_len"] = 8      # one length mismatch
    r = paired_tests(d).set_index(["pair", "criterion", "subset"])
    a = r.loc[("natural", "copy", "changed")]
    assert a.n == 6 and a.rate_orig == 1.0 and a.rate_nonl == pytest.approx(2 / 6)
    assert a.only_orig == 4 and a.only_nonl == 0 and a.p_mcnemar == pytest.approx(0.125)
    assert a.nonl_minus_orig == pytest.approx(-4 / 6) and a.lo < a.nonl_minus_orig < a.hi
    assert r.loc[("natural", "copy", "all")].n == 10 and r.loc[("natural", "copy", "changed_len")].n == 5
    assert ("natural", "any_loop", "all") not in r.index and ("icl", "any_loop", "changed") in r.index
    assert r.q_bh.notna().all()


def test_collect_flags_and_icl_nonl_criterion(monkeypatch):
    from repetition import collect
    tok, pool = CharTok(), _pool()
    monkeypatch.setattr(collect, "_tok_pool", lambda *a: (tok, pool))
    for f in (collect._prompts, collect._nonl_changed):
        f.cache_clear()
    H = {c: dict(zip(pool.prompt_id, icl_half_ids(tok, pool, c))) for c in ("icl", "icl_nonl")}
    # prompt 100: icl_nonl loops on its own newline-free half (copy) / icl_nonl loops on the ORIGINAL half (not copy)
    rows = [dict(prompt_id=100, cond="icl_nonl", gen=H["icl_nonl"][100] * 6),
            dict(prompt_id=102, cond="icl_nonl", gen=H["icl"][102] * 6),
            dict(prompt_id=100, cond="icl", gen=H["icl"][100] * 6),
            dict(prompt_id=101, cond="raw64", gen=[5, 6, 7] * 30)]
    df = pd.DataFrame([collect._row(r) for r in rows])
    df = collect._apply_icl_criterion(df, rows, "m", "mp", 3)
    assert list(df.repeats_any) == [1, 1, 1, 1] and list(df.repeats) == [1, 0, 1, 1]
    df = collect._apply_nonl_flag(df, "m", "mp", 3)
    assert list(df.nonl_changed) == [1, 1, 1, 0]
    for f in (collect._prompts, collect._nonl_changed):
        f.cache_clear()


def test_nonl_flag_absent_without_nonl_conditions():
    from repetition import collect
    df = pd.DataFrame(dict(cond=["raw64", "icl"], prompt_id=[1, 2]))
    assert "nonl_changed" not in collect._apply_nonl_flag(df, "m", "mp", 2)


def test_config_plans():
    from repetition.run_sweep import _exp, plan
    ts = plan(_exp("newline"))
    assert {(t["model"], t["revision"]) for t in ts} >= {("pythia-1.4b", "step2000"), ("pythia-1.4b", "step143000")}
    assert all(t["dtype"] == "float32" and t["conditions"] == ["raw64", "icl", "raw64_nonl", "icl_nonl"]
               and t["n"] == 1000 and t["max_new_tokens"] == 256 and t["decodings"] == [{}] for t in ts)


def test_cpu_pipeline_smoke(tmp_path, monkeypatch):
    """run_sweep.run -> collect.load_rows -> newline.paired_tests on a tiny random GPT-NeoX and a char tokenizer."""
    from transformers import AutoModelForCausalLM, GPTNeoXConfig

    from repetition import collect, newline, run_sweep
    import repetition.core.arch as arch
    import repetition.core.load as load_mod
    from repetition.core.arch import ModelSpec, Revision

    (tmp_path / "prompts").mkdir()
    p = _pool()
    p.drop(columns="text_nonl").to_parquet(tmp_path / "prompts" / "minipile_pool.parquet")
    p[["prompt_id", "text_nonl"]].to_parquet(tmp_path / "prompts" / "minipile_pool_nonl.parquet")
    spec = ModelSpec(key="tiny", hf_id="none", family="gpt_neox", tokens_per_step=1, pad_token_id=1,
                     revisions=[Revision("r0", "none", 7, 7.0)])
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(GPTNeoXConfig(
        hidden_size=32, num_attention_heads=4, num_hidden_layers=2, vocab_size=V, intermediate_size=64,
        max_position_embeddings=512, eos_token_id=0, pad_token_id=1)).eval()
    meta = dict(model="tiny", hf_id="none", revision="r0", step=7, tokens=7.0)
    for mod in (run_sweep, collect):
        monkeypatch.setattr(mod, "DATA", tmp_path)
    monkeypatch.setattr(run_sweep, "load_spec", lambda k: spec)
    monkeypatch.setattr(arch, "load_spec", lambda k: spec)
    monkeypatch.setattr(load_mod, "load", lambda s, r, d=None, device=None: (model, CharTok(), dict(meta)))
    monkeypatch.setattr(load_mod, "load_tokenizer", lambda s, r=None: CharTok())
    for f in (collect._tok_pool, collect._prompts, collect._nonl_changed):
        f.cache_clear()
    t = dict(exp="nl_smoke", block="b", model="tiny", revision="r0", dtype="float32",
             conditions=["raw64", "icl", "raw64_nonl", "icl_nonl"], n=3, max_new_tokens=24, decodings=[{}],
             batch_size=4, pool="prompts/minipile_pool.parquet", task_id=0, cost=1.0)
    run_sweep.run([t], "0/1")
    df = collect.load_rows("nl_smoke")
    assert len(df) == 12 and set(df.cond) == {"raw64", "icl", "raw64_nonl", "icl_nonl"}
    w = df.pivot_table(index="prompt_id", columns="cond", values="prompt_len")
    assert (w.raw64 == w.raw64_nonl).all() and (w.icl == w.icl_nonl).all()
    assert df.set_index(["cond", "prompt_id"]).nonl_changed.loc["raw64_nonl"].to_dict() == {100: 1, 101: 0, 102: 1}
    tdir = tmp_path / "tables"
    tdir.mkdir()
    df.to_parquet(tdir / "nl_smoke_rows.parquet", compression="zstd")
    newline.main(["--rows", "nl_smoke"])
    r = pd.read_parquet(tmp_path / "results" / "newline" / "nl_smoke" / "newline_tests.parquet")
    assert set(r.pair) == {"natural", "icl"} and set(r.subset) == {"all", "changed", "changed_len"}
    assert (r[r.subset == "changed"].n == 2).all()
    assert json.loads((tmp_path / "results" / "newline" / "nl_smoke" / "_DONE.json").read_text())["rows"] == len(r)
    for f in (collect._tok_pool, collect._prompts, collect._nonl_changed):
        f.cache_clear()
