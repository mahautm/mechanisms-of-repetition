"""Newline-removal intervention: paired test of repetition with vs without newlines.

  python -m repetition.collect newline                 # after the behaviour run (configs/exp/newline.yaml)
  python -m repetition.newline [--rows newline] [--force]

Input: DATA/tables/{rows}_rows.parquet (repetition.collect), conditions raw64 / raw64_nonl and icl / icl_nonl
(core.prompts: same prompts, newlines removed, token-length-matched, paired by prompt_id).
Per (model, revision, dtype, decoding, pair, criterion, subset), paired by prompt:
  rate_orig, rate_nonl, nonl_minus_orig with the Newcombe (1998, method 10) CI, exact McNemar p (only_orig = repeats
  with newlines only, only_nonl = without newlines only), q_bh = BH over the rows of one (subset, criterion).
  pair       natural (raw64 vs raw64_nonl) | icl (icl vs icl_nonl)
  criterion  copy (`repeats`: for ICL the loop must be the prompt)
             | any_loop (`repeats_any`, icl only, identical to copy for natural)
  subset     all          every prompt (unchanged prompts are identical pairs: they only dilute the effect)
             changed      prompts whose ids changed when newlines were removed (`nonl_changed` = 1)  <- primary
             changed_len  changed and the two prompts have the same token length (a few short documents cannot
                          refill the window)
Output: DATA/results/newline/{rows}/newline_tests.parquet (zstd) + _DONE.json; skipped when done unless --force.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from repetition.stats import bh, mcnemar_exact, newcombe_paired

PAIRS = {"natural": ("raw64", "raw64_nonl"), "icl": ("icl", "icl_nonl")}
KEY = ["model", "revision", "dtype", "decoding"]
COLS = KEY + ["step", "tokens", "cond", "prompt_id", "repeats", "repeats_any", "prompt_len", "nonl_changed"]


def _data() -> Path:
    from repetition.run_sweep import DATA
    return DATA


def paired_tests(d: pd.DataFrame) -> pd.DataFrame:
    """d: collected rows (COLS). One output row per KEY x pair x criterion x subset."""
    out = []
    for key, x in d.groupby(KEY, observed=True, dropna=False):
        for pair, (orig, nl) in PAIRS.items():
            a, b = x[x.cond == orig].set_index("prompt_id"), x[x.cond == nl].set_index("prompt_id")
            ids = a.index.intersection(b.index)
            if not len(ids):
                continue
            a, b = a.loc[ids], b.loc[ids]
            changed = b.nonl_changed.fillna(0).astype(int).to_numpy() == 1
            same_len = a.prompt_len.to_numpy() == b.prompt_len.to_numpy()
            subsets = {"all": np.ones(len(ids), bool), "changed": changed, "changed_len": changed & same_len}
            crits = {"copy": "repeats"} if pair == "natural" else {"copy": "repeats", "any_loop": "repeats_any"}
            for crit, col in crits.items():
                for sub, m in subsets.items():
                    o, n = a[col].to_numpy()[m].astype(int), b[col].to_numpy()[m].astype(int)
                    diff, lo, hi = newcombe_paired(n, o) if len(o) else (np.nan,) * 3
                    only_nonl, only_orig, p = mcnemar_exact(o, n) if len(o) else (0, 0, np.nan)
                    out.append(dict(zip(KEY, key), step=x.step.iloc[0], tokens=x.tokens.iloc[0], pair=pair,
                                    criterion=crit, subset=sub, n=int(m.sum()), n_all=len(ids),
                                    rate_orig=o.mean() if len(o) else np.nan, rate_nonl=n.mean() if len(n) else np.nan,
                                    nonl_minus_orig=diff, lo=lo, hi=hi, only_orig=only_orig, only_nonl=only_nonl,
                                    p_mcnemar=p))
    r = pd.DataFrame(out)
    if len(r):
        r["q_bh"] = np.nan
        for _, g in r.groupby(["subset", "criterion"]):
            ok = g.p_mcnemar.notna()
            if ok.any():
                r.loc[g.index[ok], "q_bh"] = bh(g.p_mcnemar[ok].to_numpy())[1]
        r = r.sort_values(["subset", "criterion", "pair", "model", "step"], na_position="last").reset_index(drop=True)
    return r


def load(rows: str) -> pd.DataFrame:
    p = _data() / "tables" / f"{rows}_rows.parquet"
    d = pd.read_parquet(p, columns=COLS, filters=[("cond", "in", [c for pr in PAIRS.values() for c in pr])])
    return d


def main(argv=None):
    from repetition.core.io import is_done, mark_done
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="newline", help="behaviour table: tables/{rows}_rows.parquet")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    out = _data() / "results" / "newline" / a.rows
    if is_done(out) and not a.force:
        print(f"{out} done (use --force to recompute)")
        return
    r = paired_tests(load(a.rows))
    out.mkdir(parents=True, exist_ok=True)
    r.to_parquet(out / "newline_tests.parquet", compression="zstd")
    mark_done(out, rows=len(r), source=f"tables/{a.rows}_rows.parquet")
    pd.set_option("display.width", 220)
    cols = ["model", "revision", "pair", "criterion", "subset", "n", "rate_orig", "rate_nonl", "nonl_minus_orig", "lo",
            "hi", "only_orig", "only_nonl", "p_mcnemar", "q_bh"]
    print(r[r.subset != "all"][cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
