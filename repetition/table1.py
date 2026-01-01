"""Table 1 (final checkpoints, 1000 prompts, 1000 new tokens, greedy, fp32) from tables/table1_rates.parquet.

Every model is run as its tokenizer does by default: Llama-3.2 and Apertus with a start-of-text token, Pythia and OLMo
without. The last column is the other setting. Rates with 95% Wilson intervals.
    python -m repetition.table1        -> tables/table1_main.parquet, tables/table1_main.md
"""
from __future__ import annotations

import pandas as pd

from repetition.run_sweep import DATA

ORDER = ["pythia-70m", "pythia-1.4b", "pythia-6.9b", "olmo1b-0724", "olmo2-0425-1b", "olmo2-1124-7b", "llama32-1b",
         "apertus-8b"]
NAMES = {"pythia-70m": "Pythia-70M", "pythia-1.4b": "Pythia-1.4B", "pythia-6.9b": "Pythia-6.9B",
         "olmo1b-0724": "OLMo-1B-0724", "olmo2-0425-1b": "OLMo-2-1B", "olmo2-1124-7b": "OLMo-2-7B",
         "llama32-1b": "Llama-3.2-1B", "apertus-8b": "Apertus-8B"}
DEFAULT_BOS = {"llama32-1b", "apertus-8b"}          # tokenizer adds BOS by default


def build() -> pd.DataFrame:
    r = pd.read_parquet(DATA / "tables" / "table1_rates.parquet")
    r = r[r.cond.isin(["raw32", "raw64", "icl"])]
    out = []
    for m in ORDER:
        bos = r[r.model == f"{m}-bos"]
        nob = r[r.model == m]
        prim, sec = (bos, nob) if m in DEFAULT_BOS else (nob, bos)
        row = {"model": NAMES[m], "primary_bos": m in DEFAULT_BOS}
        for c in ["raw32", "raw64", "icl"]:
            p = prim[prim.cond == c]
            s = sec[sec.cond == c]
            if len(p):
                row |= {f"{c}": p.rate.iloc[0], f"{c}_lo": p.lo.iloc[0], f"{c}_hi": p.hi.iloc[0], f"{c}_n": int(p.n.iloc[0])}
            if c == "icl" and len(p):
                row |= {"icl_any": p.rate_any.iloc[0]}
            row[f"{c}_other_arm"] = s.rate.iloc[0] if len(s) else float("nan")
        out.append(row)
    return pd.DataFrame(out)


def loops() -> pd.DataFrame:
    """Loop descriptors of the primary arm, over the generations that repeat: median [quartiles] of the cycle length
    (tokens), the onset (generated tokens before the loop) and the number of copies = (length - onset) / cycle length.
    For ICL the loop is the prompt, so length = |P| and onset = 0 by definition: Natural only is worth printing."""
    r = pd.read_parquet(DATA / "tables" / "table1_rows.parquet",
                        columns=["model", "cond", "repeats", "period", "onset", "n_copies"])
    out = []
    for m in ORDER:
        for c in ["raw32", "raw64", "icl"]:
            x = r[(r.model == (f"{m}-bos" if m in DEFAULT_BOS else m)) & (r.cond == c) & r.repeats.astype(bool)]
            row = {"model": NAMES[m], "cond": c, "n_loops": len(x), "one_token": float((x.period == 1).mean())}
            for q in ["period", "onset", "n_copies"]:
                row |= dict(zip([q, f"{q}_q1", f"{q}_q3"], x[q].quantile([.5, .25, .75])))
            out.append(row)
    return pd.DataFrame(out)


def loops_md(t: pd.DataFrame, cond: str = "raw64") -> str:
    f = lambda x, q: f"{x[q]:.0f} [{x[q + '_q1']:.0f}-{x[q + '_q3']:.0f}]"
    lines = ["| Model | Looping generations | Cycle length (tokens) | Onset (tokens) | Copies |", "|---|---|---|---|---|"]
    lines += [f"| {x.model} | {x.n_loops} | {f(x, 'period')} | {f(x, 'onset')} | {f(x, 'n_copies')} |"
              for _, x in t[t.cond == cond].iterrows()]
    return "\n".join(lines)


def to_md(t: pd.DataFrame) -> str:
    pct = lambda v: "–" if pd.isna(v) else f"{100 * v:.1f}"
    lines = ["| Model | BOS (default) | Natural-32 | Natural-64 | ICL copies prompt | ICL any loop | ICL, other arm |",
             "|---|---|---|---|---|---|---|"]
    for _, x in t.iterrows():
        ci = lambda c: f"{pct(x[c])} [{pct(x[c + '_lo'])}, {pct(x[c + '_hi'])}]" if not pd.isna(x.get(c)) else "–"
        lines.append(f"| {x.model} | {'yes' if x.primary_bos else 'no'} | {ci('raw32')} | {ci('raw64')} | {ci('icl')} | "
                     f"{pct(x.get('icl_any'))} | {pct(x['icl_other_arm'])} |")
    return "\n".join(lines)


def main():
    t = build()
    t.to_parquet(DATA / "tables" / "table1_main.parquet", compression="zstd")
    md = to_md(t)
    (DATA / "tables" / "table1_main.md").write_text(md + "\n")
    lp = loops()
    lp.to_parquet(DATA / "tables" / "table1_loops.parquet", compression="zstd")
    (DATA / "tables" / "table1_loops.md").write_text(loops_md(lp) + "\n")
    print(md, loops_md(lp), sep="\n\n")


if __name__ == "__main__":
    main()
