"""Effect of removing each head on Natural repetition and on copying, per checkpoint -> tables/head_effects.parquet

  python -m repetition.head_effects [--survivor] [--icl all]

delta = C(ablated) - C(intact), averaged over a prompt's readouts (unit = prompt); delta < 0: the head supports repetition.
  Natural  64-token prompts whose generation loops, read at the first token of copies 2-4 (k = 1-3)
  copying  prompts that the model copies at that checkpoint, read at the first token of copies 3 and 4 (k = 2, 3; copy 2
           is part of the prompt). With fewer than MIN_COPIED such prompts, copying is not tested (icl_tested = False).
In both cases the target is the token the intact model ranks first.
A head has an effect if q < .05 (two-sided Wilcoxon signed-rank test, Benjamini-Hochberg over all heads of the model) and
|mean delta| >= 0.1. Category: shared (both conditions, same sign), natural, icl (one condition only), opposite, none.

--survivor  Natural only on prompts that loop at every trained checkpoint of the model
--icl all   copying on all prompts, k = 1-3. The competitor in C is the intact model's top token, so any perturbation lowers
            it on average; where the target is not the top token this alone gives delta > 0. An effect must then also
            change log p(target) in the same direction by at least TARGET_SHARE of delta.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy import stats

from repetition.stats import bh

COLS = ["level", "model", "revision", "step", "mode", "layer", "head", "n_ablated", "prompt_id", "cond", "condition",
        "k", "delta", "d_logp"]
EFFECT, Q, TARGET_SHARE = 0.1, 0.05, 0.25
MIN_COPIED = 50
N_LAYERS = {"pythia-1.4b": 24, "olmo2-0425-1b": 16, "olmo1b-0724": 16, "pythia-70m": 6}


def copied_prompts(model: str, revision: str) -> set:
    """ICL prompts whose generation copies the prompt (tables/development_rows.parquet)."""
    r = pd.read_parquet(_data() / "tables" / "development_rows.parquet", columns=["prompt_id", "repeats"],
                        filters=[("model", "==", model), ("revision", "==", revision), ("cond", "==", "icl")])
    assert len(r), f"no development ICL rows for {model} {revision}"
    return set(r[r.repeats == 1].prompt_id)


def _data():
    from repetition.run_sweep import DATA
    return DATA


def _stats(g: pd.DataFrame, out: list, rule: bool = True):
    for key, x in g.groupby(["model", "revision", "step", "mode", "condition"], observed=True):
        piv = x.pivot_table(index="prompt_id", columns=["layer", "head"], values="delta")
        p = np.array([stats.wilcoxon(piv[c].dropna()).pvalue if piv[c].dropna().abs().sum() > 0 else 1.0
                      for c in piv.columns])
        q = bh(p)[1]
        m = piv.mean()
        lp = x.groupby(["layer", "head"]).d_logp.mean()
        for (l, h), mm, pp, qq, n in zip(piv.columns, m.values, p, q, piv.notna().sum().values):
            ld = bool(qq < Q and abs(mm) >= EFFECT)
            out.append(dict(zip(["model", "revision", "step", "mode", "condition"], key), layer=int(l),
                            head=int(h), mean=float(mm), p=float(pp), q=float(qq), n=int(n),
                            dlogp=float(lp[(l, h)]), passes_ld=ld,
                            passes=ld and (not rule or key[-1] != "icl" or lp[(l, h)] / mm >= TARGET_SHARE)))


def head_table(abl_exp: str = "heads", modes=("zero", "mean", "freeze_rms"), survivor: bool = False,
               icl: str = "copied") -> pd.DataFrame:
    root = _data() / "results" / "ablation" / abl_exp
    out = []
    for mdir in sorted(p for p in root.iterdir() if p.is_dir()):
        frames = []
        for rdir in sorted(p for p in mdir.iterdir() if p.is_dir()):
            files = [str(f) for f in rdir.glob("*/*/ablate.parquet") if (f.parent / "_DONE.json").exists()]
            if not files:
                continue
            filt = ((ds.field("level") == "readout") & ds.field("condition").isin(["natural", "icl"])
                    & ds.field("k").isin([1, 2, 3]) & ds.field("mode").isin(list(modes)))
            t = ds.dataset(files).to_table(columns=COLS, filter=filt).to_pandas()
            t = t[(t.n_ablated == 1) & ((t.condition == "icl") | (t.cond == "raw64"))]
            for m in t["mode"].unique():                 # a mode still running must not enter the BH family
                have = t[t["mode"] == m].layer.nunique()
                if have < N_LAYERS[mdir.name]:
                    print(f"{mdir.name} {rdir.name} {m}: {have} layers only, skipped", flush=True)
                    t = t[t["mode"] != m]
            if t.empty:
                continue
            if icl == "copied":
                cop = copied_prompts(mdir.name, rdir.name) & set(t[t.condition == "icl"].prompt_id)
                t = t[(t.condition == "natural")
                      | ((t.prompt_id.isin(cop) & t.k.isin([2, 3])) if len(cop) >= MIN_COPIED else False)]
            g = t.groupby(["model", "revision", "step", "mode", "condition", "prompt_id", "layer", "head"],
                          observed=True)[["delta", "d_logp"]].mean().reset_index()
            if not survivor:
                _stats(g, out, rule=icl == "all")
            else:
                frames.append(g)
            print(f"{mdir.name} {rdir.name}: done", flush=True)
        if survivor and frames:
            g = pd.concat(frames, ignore_index=True)
            nat = g[(g.condition == "natural") & (g.step > 0)]
            sets = [set(x.prompt_id) for _, x in nat.groupby("step")]
            keep = set.intersection(*sets) if sets else set()
            print(f"{mdir.name}: {len(keep)} prompts loop at every trained checkpoint", flush=True)
            g = g[(g.condition == "icl") | g.prompt_id.isin(keep)]
            _stats(g, out, rule=icl == "all")
    long = pd.DataFrame(out)
    w = long.pivot_table(index=["model", "revision", "step", "mode", "layer", "head"], columns="condition",
                         values=["mean", "q", "passes", "passes_ld", "dlogp", "n"], aggfunc="first")
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reset_index()
    w["icl_tested"] = w.n_icl.notna()
    for c in ("passes_natural", "passes_icl", "passes_ld_natural", "passes_ld_icl"):
        w[c] = w[c].eq(True)                             # not tested (NaN) -> does not pass
    w["S"] = 0.5 * (w.mean_icl + w.mean_natural)
    w["D"] = 0.5 * (w.mean_icl - w.mean_natural)
    same = np.sign(w.mean_icl) == np.sign(w.mean_natural)
    for col, s in (("category", "passes"), ("category_ld", "passes_ld")):
        pn, pi = w[f"{s}_natural"], w[f"{s}_icl"]
        w[col] = np.select([pn & pi & same, pn & pi & ~same, pn, pi], ["shared", "opposite", "natural", "icl"], "none")
    return w


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", nargs="+", default=["heads"])
    ap.add_argument("--survivor", action="store_true")
    ap.add_argument("--icl", choices=["copied", "all"], default="copied")
    a = ap.parse_args(argv)
    w = pd.concat([head_table(e, survivor=a.survivor, icl=a.icl) for e in a.ablation
                   if (_data() / "results" / "ablation" / e).exists()], ignore_index=True)
    out = _data() / "tables" / ("head_effects" + ("_survivor" if a.survivor else "")
                                + ("_all_prompts" if a.icl == "all" else "") + ".parquet")
    w.to_parquet(out, compression="zstd", index=False)
    print(w.groupby(["model", "mode", "step", "category"]).size().unstack(fill_value=0).to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
