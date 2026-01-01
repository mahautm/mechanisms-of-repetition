"""Does sampling stop loops from starting, or break them once they run? CPU, on the stored decoding runs.

  python -m repetition.start_hold      -> tables/start_hold.parquet (rates + CIs), tables/start_hold_rows.parquet

Natural (raw64). A run = maximal stretch where t[k] == t[k+p]; it holds span/p copies. A single repeated token is read as
period 2 (4 in a row = 2 copies), as in the detector.
  started c   the generation contains a run with >= c copies; `16` variants also need a span >= 16 tokens, because two
              copies of a 2-token cycle ("- - - -") occur in ordinary text
  held        among started: some such run reaches the end of the generation (cut at end-of-text)
  next64      among started runs with 64 tokens left: the first one is still running 64 tokens after its c-th copy
              (no reward for loops that start just before the end). End-of-text within the 64 counts as leaving.
ICL. The prompt is P P. first = first token is P[0]; copy1 = first |P| tokens are P; full = the copy runs to the end.
  next64      among prompts with copies 3 and 4 written: the copy continues for 64 more tokens (4 copies in context).
Unit = prompt; the 3 seeds are averaged within prompt; percentile bootstrap over prompts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from repetition.collect import _prompts
from repetition.core.io import read_jsonl_gz
from repetition.run_sweep import DATA

L = 256


def runs(gen, min_copies: int = 2):
    """[(reached, start, end, period)] of maximal runs with >= min_copies copies; `reached` = index after that copy."""
    t = np.asarray(gen)
    n, out = len(t), []
    for p in range(1, n // min_copies + 1):
        eq = np.concatenate([[False], t[:-p] == t[p:], [False]])
        d = np.flatnonzero(eq[1:] != eq[:-1])
        for a, b in zip(d[::2], d[1::2]):              # t[a:b] == t[a+p:b+p]; span a .. b+p
            unit = max(p, 2)
            if b + p - a >= min_copies * unit:
                out.append((int(a + min_copies * unit), int(a), int(b + p), p))
    return sorted(out)


def natural_row(gen, eos_pos) -> dict:
    x, n = {}, len(gen)
    R2 = runs(gen, 2)
    for c in (2, 4):
        R = R2 if c == 2 else [(a + c * max(p, 2), a, e, p) for _, a, e, p in R2 if e - a >= c * max(p, 2)]
        for tag, need in (("", 0), ("_16", 16)):
            S = sorted((max(r, a + need), a, e, p) for r, a, e, p in R if e - a >= need)
            x[f"started{c}{tag}"] = float(bool(S))
            x[f"held{c}{tag}"] = float(any(e == n for _, _, e, _ in S)) if S else np.nan
            ok = [s for s in S if s[0] + 64 <= L]
            x[f"next64_{c}{tag}"] = float(ok[0][2] >= ok[0][0] + 64) if ok else np.nan
            x[f"period{c}{tag}"] = S[0][3] if S else np.nan
    return x


def icl_row(gen, P) -> dict:
    q = len(P)
    ref = np.resize(P, L)
    g = np.full(L, -1)
    g[: len(gen)] = gen
    bad = np.flatnonzero(g != ref)
    k = int(bad[0]) if len(bad) else L
    return dict(copied=k, first=float(k >= 1), copy1=float(k >= q), full=float(k >= L),
                full_given_first=float(k >= L) if k >= 1 else np.nan, full_given_copy1=float(k >= L) if k >= q else np.nan,
                next64_4=float(k >= min(2 * q + 64, L)) if k >= 2 * q else np.nan, period=q)


def main():
    rows = []
    for f in sorted((DATA / "results" / "behavior" / "decoding").glob("*/*/float32-L256-*/*/rows.jsonl.gz")):
        model, rev, parts, dec = f.parents[3].name, f.parents[2].name, f.parents[1].name.split("-"), f.parent.name
        P = _prompts(model, next(p for p in parts if p.startswith("mp")), int(parts[2][1:]))
        arm, seed = (dec.rsplit("-s", 1) + ["0"])[:2] if dec.startswith("sample") else (dec, "0")
        for r in read_jsonl_gz(f):
            if r["cond"] not in ("raw64", "icl"):
                continue
            pid = int(r["prompt_id"])
            x = natural_row(r["gen"], r["eos_pos"]) if r["cond"] == "raw64" else icl_row(r["gen"], P[pid])
            rows.append(dict(model=model, revision=rev, arm=arm, seed=int(seed), cond=r["cond"], prompt_id=pid,
                             eos=float(r["eos_pos"] >= 0), h0=r["entropy"][0] if r["entropy"] else np.nan, **x))
        print(model, rev, dec, flush=True)
    d = pd.DataFrame(rows)
    d.to_parquet(DATA / "tables" / "start_hold_rows.parquet", compression="zstd", index=False)
    out, rng = [], np.random.default_rng(0)
    for key, g in d.groupby(["model", "revision", "arm", "cond"]):
        for m in [c for c in g.columns if c.split("_")[0] in ("eos", "first", "copy1", "full", "next64")
                  or c.startswith(("started", "held"))]:
            pp = g.dropna(subset=[m]).groupby("prompt_id")[m].agg(["sum", "count"]).to_numpy(float)
            if len(pp) == 0:
                continue
            b = pp[rng.integers(len(pp), size=(1000, len(pp)))].sum(1)
            lo, hi = np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])
            out.append(dict(zip(["model", "revision", "arm", "cond"], key), measure=m, rate=pp[:, 0].sum() / pp[:, 1].sum(),
                            lo=lo, hi=hi, n_gen=int(pp[:, 1].sum()), n_prompts=len(pp)))
    pd.DataFrame(out).to_parquet(DATA / "tables" / "start_hold.parquet", compression="zstd", index=False)


if __name__ == "__main__":
    main()
