"""rows.jsonl.gz -> two parquet tables per experiment, and a rate summary.

  python -m repetition.collect EXP

  {DATA}/tables/{exp}_rows.parquet   one row per prompt x condition (no token lists). The detector is
                                     recomputed from the stored tokens (repetition.core.detect).
  {DATA}/tables/{exp}_rates.parquet  per (model, revision, dtype, len, N, batch, decoding, cond): n, rate,
                                     Wilson CI, and the same for the strict criterion. Derived subsets:
      icl|raw32=0   ICL-from-non-repeating: raw32 did not repeat at this checkpoint
      icl|raw32=1   Natural-duplication:    raw32 repeated at this checkpoint
      icl|fixed0    prompts whose raw32 did not repeat at the model's earliest revision in the experiment,
                    followed at every revision (fixed membership; no selection that moves with training)
    Membership always comes from the GREEDY raw32 of the same (model, revision, dtype, len, N), also for
    sampled decodings (one sampled draw is noise, not a property of the prompt).

Copying: an icl generation counts as repeating only if the
paper's detector fires AND the trailing cycle is the prompt P itself (any rotation; or a divisor of P when P is
periodic). The any-loop flag is stored as `repeats_any` (all
conditions; equal to `repeats` outside icl) and as `rate_any` in the rates table.
icl_nonl (newline-removal intervention) follows the same rule with P = its own newline-free block
(core.prompts.icl_half_ids). For raw64/raw64_nonl and icl/icl_nonl rows, `nonl_changed` = 1 when removing newlines
changed the prompt ids (0: the window had no newline, the pair is identical); NaN for other conditions. It is only
computed when the experiment has newline-free conditions.
"""
from __future__ import annotations

import json
import re
import sys

import numpy as np
import pandas as pd

from functools import lru_cache

from repetition.core.detect import describe_loop, paper_repeats
from repetition.core.io import read_jsonl_gz
from repetition.run_sweep import DATA

KEEP = ["prompt_id", "pool_rank", "cond", "prompt_len", "single", "single_len", "eos_pos"]
GROUP = ["model", "revision", "step", "tokens", "dtype", "len", "N", "batch", "pool", "decoding"]
MEMBER = ["model", "revision", "dtype", "len", "N", "pool"]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return float(p), float(c - h), float(c + h)


def _row(r: dict) -> dict:
    gen = r["gen"]
    x = {k: r.get(k) for k in KEEP}
    p, onset, copies, _ = describe_loop(gen)
    x.update(repeats=int(paper_repeats(gen)), period=p, onset=onset, n_copies=copies, gen_len=len(gen))
    x["repeats_strict"] = int(p > 0 and copies >= 4 and len(gen) - onset >= 16)
    ent = r.get("entropy") or []
    x["entropy_first"] = ent[0] if ent else np.nan
    x["entropy_end"] = ent[-1] if ent else np.nan
    x["margin_min"] = min(r["margin"]) if r.get("margin") else np.nan
    x["margin_first"] = r["margin"][0] if r.get("margin") else np.nan
    lp, pe = r.get("prompt_logp"), r.get("prompt_entropy")
    if lp:
        h = len(lp) // 2
        x["prompt_nll"] = -float(np.mean(lp))
        x["prompt_nll_2nd_half"] = -float(np.mean(lp[h:]))      # for icl: the copied half
        x["prompt_entropy_last"] = pe[-1]                          # entropy at the prompt end
        x["prompt_entropy_2nd_half"] = float(np.mean(pe[h:]))
    return x


def loop_is_prompt(cycle, prompt) -> bool:
    """The trailing cycle is the prompt: a rotation of P, or of P's own period when P is periodic."""
    c, P = list(cycle or []), list(prompt)
    if not c or not P or len(P) % len(c):
        return False
    t = c * (len(P) // len(c))
    return any(t[i:] + t[:i] == P for i in range(len(c)))


@lru_cache(maxsize=None)
def _tok_pool(model: str, pool: str, n: int):
    from repetition.core.arch import load_spec
    from repetition.core.load import load_tokenizer
    from repetition.core.prompts import load_pool
    tok = load_tokenizer(load_spec(model))
    return tok, load_pool(DATA / "prompts" / (pool.replace("mp", "minipile_pool", 1) + ".parquet"), n)


@lru_cache(maxsize=None)
def _prompts(model: str, pool: str, n: int, cond: str = "icl") -> dict:
    """{prompt_id: P}, P = the block that icl (the raw32 ids) or icl_nonl tiles twice (core.prompts, without BOS)."""
    from repetition.core.prompts import icl_half_ids
    tok, pl = _tok_pool(model, pool, n)
    return {int(pid): ids for pid, ids in zip(pl.prompt_id, icl_half_ids(tok, pl, cond))}


ICL_CONDS = ("icl", "icl_nonl")


@lru_cache(maxsize=None)
def _nonl_changed(model: str, pool: str, n: int) -> dict:
    """{cond: {prompt_id: 0/1}} for the four conditions of the newline pairs: did removing newlines change the ids?"""
    from repetition.core.prompts import NONL, condition_ids
    tok, pl = _tok_pool(model, pool, n)
    out = {}
    for nl, orig in NONL.items():
        a, b = condition_ids(tok, pl, orig), condition_ids(tok, pl, nl)
        flags = {int(pid): int(x != y) for pid, x, y in zip(pl.prompt_id, a, b)}
        out[orig] = out[nl] = flags
    return out


def _apply_icl_criterion(df: pd.DataFrame, rows: list[dict], model: str, pool: str, n: int) -> pd.DataFrame:
    df["repeats_any"] = df["repeats"]
    for cond in ICL_CONDS:
        icl = (df.cond == cond).to_numpy()
        if not icl.any():
            continue
        P = _prompts(model, pool, n, cond)
        copy = np.array([int(c and loop_is_prompt(describe_loop(r["gen"])[3], P[int(r["prompt_id"])]))
                         for r, c in zip(rows, icl)])
        df.loc[icl, "repeats"] = df.loc[icl, "repeats_any"].to_numpy() * copy[icl]
        df.loc[icl, "repeats_strict"] = df.loc[icl, "repeats_strict"].to_numpy() * copy[icl]
    return df


def _apply_nonl_flag(df: pd.DataFrame, model: str, pool: str, n: int) -> pd.DataFrame:
    from repetition.core.prompts import NONL
    if not df.cond.isin(list(NONL)).any():
        return df
    ch = _nonl_changed(model, pool, n)
    df["nonl_changed"] = [ch[c].get(int(p), np.nan) if c in ch else np.nan for c, p in zip(df.cond, df.prompt_id)]
    return df


def load_rows(exp: str) -> pd.DataFrame:
    frames = []
    for done in sorted((DATA / "results" / "behavior" / exp).glob("*/*/*/*/_DONE.json")):
        meta = json.loads(done.read_text())
        d = done.parent
        rows = list(read_jsonl_gz(d / "rows.jsonl.gz"))
        df = pd.DataFrame([_row(r) for r in rows])
        for k in ("model", "revision", "step", "tokens", "dtype", "rev_sha", "code_sha", "gpu"):
            df[k] = meta.get(k)
        m = re.fullmatch(r"(\w+)-L(\d+)-N(\d+)-B(\d+)(?:-(\w+))?", d.parent.name)
        _, L, N, B, pool = m.groups()
        df = _apply_icl_criterion(df, rows, meta.get("model"), pool or "mp", int(N))
        df = _apply_nonl_flag(df, meta.get("model"), pool or "mp", int(N))
        df["decoding"], df["len"], df["N"], df["batch"], df["pool"] = d.name, int(L), int(N), int(B), pool or "mp"
        df["tok_per_s"] = meta.get("tok_per_s")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _membership(df: pd.DataFrame) -> pd.DataFrame:
    """Greedy raw32 flags per (MEMBER, prompt_id), plus the fixed set from each model's earliest revision."""
    g = df[(df.decoding == "greedy") & (df.cond == "raw32")]
    flags = g.groupby(MEMBER + ["prompt_id"]).agg(raw32=("repeats", "max"), raw32_strict=("repeats_strict", "max"),
                                                 step=("step", "first")).reset_index()
    fixed = {}
    for key, d in flags.groupby(["model", "dtype", "len", "N", "pool"]):
        steps = d.dropna(subset=["step"])
        if not len(steps):
            continue
        first = steps[steps.step == steps.step.min()]
        fixed[key] = set(first.prompt_id[first.raw32 == 0])
    flags["fixed0"] = [int(pid in fixed.get((m, dt, L, N, pl), set()))
                       for m, dt, L, N, pl, pid in zip(flags.model, flags.dtype, flags.len, flags.N, flags.pool,
                                                       flags.prompt_id)]
    return flags.drop(columns="step")


def _agg(parts: list[pd.DataFrame], col: str, suffix: str) -> pd.DataFrame:
    allp = pd.concat(parts, ignore_index=True)
    out = []
    for g, d in allp.groupby(GROUP + ["subset"], dropna=False):
        p, lo, hi = wilson(d[col].sum(), len(d))
        out.append({**dict(zip(GROUP, g[:-1])), "cond": g[-1], f"n{suffix}": len(d),
                    f"rate{suffix}": p, f"lo{suffix}": lo, f"hi{suffix}": hi})
    return pd.DataFrame(out)


def rates(df: pd.DataFrame) -> pd.DataFrame:
    mem = _membership(df)
    icl = df[df.cond == "icl"].merge(mem, on=MEMBER + ["prompt_id"], how="left")
    prim = [df.assign(subset=df.cond),
            icl[icl.raw32 == 0].assign(subset="icl|raw32=0"),
            icl[icl.raw32 == 1].assign(subset="icl|raw32=1"),
            icl[icl.fixed0 == 1].assign(subset="icl|fixed0")]
    strict = [df.assign(subset=df.cond),                      # strict flag, strict membership
              icl[icl.raw32_strict == 0].assign(subset="icl|raw32=0"),
              icl[icl.raw32_strict == 1].assign(subset="icl|raw32=1"),
              icl[icl.fixed0 == 1].assign(subset="icl|fixed0")]
    a = _agg(prim, "repeats", "")
    b = _agg(strict, "repeats_strict", "_strict")
    z = _agg(prim, "repeats_any", "_any")[GROUP + ["cond", "rate_any", "lo_any", "hi_any"]]
    for c in GROUP:   # NaN keys (synthetic revisions have no step) must still match in the merge
        a[c], b[c], z[c] = a[c].astype(str), b[c].astype(str), z[c].astype(str)
    r = a.merge(b, on=GROUP + ["cond"], how="left").merge(z, on=GROUP + ["cond"], how="left")
    for c in ("step", "tokens", "len", "N", "batch"):
        r[c] = pd.to_numeric(r[c], errors="coerce")
    return r


def main():
    exp = sys.argv[1]
    df = load_rows(exp)
    tdir = DATA / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(tdir / f"{exp}_rows.parquet", compression="zstd")
    r = rates(df)
    r.to_parquet(tdir / f"{exp}_rates.parquet", compression="zstd")
    pd.set_option("display.width", 220)
    cols = ["model", "revision", "dtype", "decoding", "cond", "n", "rate", "lo", "hi", "rate_strict"]
    print(r.sort_values(["model", "step", "dtype", "decoding", "cond"])[cols].to_string(
        index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nthroughput (tok/s):", df.groupby(["model", "revision", "dtype", "decoding"]).tok_per_s.first().to_dict())


if __name__ == "__main__":
    main()
