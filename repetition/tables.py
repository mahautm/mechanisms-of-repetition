"""Condenses the raw results in $REPETITION_DATA into the small tables that the figures and the report read.

  python -m repetition.tables [NAME ...]      -> data/tables/*.parquet   (default: all; about 10 minutes on CPU)

The tables in the repository were made with this command. Run it only after the full pipeline (scripts/full_pipeline.sh).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.stats import wilcoxon

from repetition.core.arch import load_spec
from repetition.figures.style import FINAL, TABLES
from repetition.head_effects import MIN_COPIED, copied_prompts
from repetition.run_sweep import DATA
from repetition.stats import bh

T, R = DATA / "tables", DATA / "results"
EXPS = ["development", "main", "table1", "decoding", "long1000", "newline", "init_survey", "init_seeds"]
SETS = "heads"                                   # experiment name of the ablations


def save(d: pd.DataFrame, name: str):
    TABLES.mkdir(parents=True, exist_ok=True)
    f = TABLES / f"{name}.parquet"
    d.reset_index(drop=True).to_parquet(f, compression="zstd", index=False)
    print(f"{name}: {len(d)} rows, {f.stat().st_size / 1e6:.2f} MB", flush=True)


def ci(v, n: int = 2000):
    v = np.asarray(v, float)
    b = np.random.default_rng(0).integers(len(v), size=(n, len(v)))
    return np.quantile(v[b].mean(1), [.025, .975])


def flags(d: pd.DataFrame, *cols) -> pd.DataFrame:
    return d.astype({c: bool for c in cols})


# ---------------------------------------------------------------- behaviour
def rates():
    """Share of prompts that repeat, per experiment, checkpoint, decoding and condition, with Wilson intervals."""
    out = [pd.read_parquet(T / f"{e}_rates.parquet").assign(exp=e) for e in EXPS]
    c = ["exp", "model", "revision", "step", "len", "decoding", "cond", "n", "rate", "lo", "hi", "rate_any", "rate_strict"]
    d = pd.concat(out)[c]
    save(d[~d.cond.str.contains("|", regex=False)], "rates")


def rows():
    """Per-prompt outcomes (greedy)."""
    k = ["model", "revision", "step", "cond", "prompt_id"]
    for e in ("development", "main"):
        d = pd.read_parquet(T / f"{e}_rows.parquet", columns=k + ["decoding", "repeats", "repeats_any"])
        save(flags(d[d.decoding == "greedy"].drop(columns="decoding"), "repeats", "repeats_any"), f"{e}_rows")
    x = ["repeats", "repeats_any", "period", "onset", "n_copies", "gen_len"]
    d = pd.concat([pd.read_parquet(T / f"{e}_rows.parquet", columns=k + x).assign(exp=e) for e in ("table1", "long1000")])
    save(flags(d, "repeats", "repeats_any"), "rows_1000_tokens")


def newline():
    save(pd.read_parquet(R / "newline" / "newline" / "newline_tests.parquet"), "newline_tests")


def _copy_file(f):
    from repetition.collect import _prompts, loop_is_prompt
    from repetition.core.detect import describe_loop, paper_repeats
    from repetition.core.io import read_jsonl_gz
    m, rev, q = f.parents[3].name, f.parents[2].name, f.parents[1].name.split("-")
    P, out = _prompts(m, next(x for x in q if x.startswith("mp")), int(q[2][1:])), []
    for r in read_jsonl_gz(f):
        if r["cond"] == "icl":
            p, g = P[int(r["prompt_id"])], r["gen"]
            out.append(dict(model=m, step=load_spec(m).revision(rev).step, prompt_id=r["prompt_id"], prompt_len=len(p),
                            gen_len=len(g), copied=copied(g, p),
                            repeats=bool(paper_repeats(g) and loop_is_prompt(describe_loop(g)[3], p))))
    return out


COPY_STEPS = (1000, 2000, 5000, 10000, 36000, 143000, 1907359)


def copy_lengths():
    """Tokens of the prompt that the greedy generation copies before its first error."""
    from concurrent.futures import ProcessPoolExecutor
    fs = [f for m in ("pythia-1.4b", "olmo2-0425-1b", "pythia-70m")
          for f in sorted((R / "behavior" / "main" / m).glob("*/float32-L256-*/greedy/rows.jsonl.gz"))
          if f.parents[2].name != "main" and load_spec(m).revision(f.parents[2].name.replace("_", ":")).step in COPY_STEPS]
    with ProcessPoolExecutor(4) as ex:
        save(pd.DataFrame([r for x in ex.map(_copy_file, fs) for r in x]), "copy_lengths")


def copied(gen, p) -> int:
    g = np.asarray(gen)
    ok = g == np.resize(p, len(g))
    return len(g) if ok.all() else int(ok.argmin())


# ---------------------------------------------------------------- heads
def heads():
    save(pd.read_parquet(T / "head_effects.parquet"), "head_effects")


def readouts(path, cols, extra):
    """Rows of a teacher-forced table at the readouts of Fig 2: {condition: frame}, one row per readout and component."""
    t = ds.dataset(path).to_table(columns=cols, filter=ds.field("condition").isin(["natural", "icl"]) &
                                  ds.field("k").isin([1, 2, 3]) & extra).to_pandas()
    return t


def fig2_split(t, model, rev) -> dict:
    cop = copied_prompts(model, rev)
    d = {"natural": t[(t.condition == "natural") & (t.cond == "raw64")],
         "icl": t[(t.condition == "icl") & t.k.isin([2, 3]) & t.prompt_id.isin(cop)]}
    return {c: x for c, x in d.items() if c == "natural" or x.prompt_id.nunique() >= MIN_COPIED}


def contrast():
    """Contrast C of the intact model at the readouts of Fig 2."""
    out = []
    for f in sorted((R / "ablation" / SETS).glob("*/*/float32-mean/L00-*/ablate.parquet")):
        m, rev = f.parents[3].name, f.parents[2].name
        t = readouts(f, ["prompt_id", "cond", "condition", "k", "ld_clean"], (ds.field("level") == "readout") &
                     (ds.field("n_ablated") == 1) & (ds.field("layer") == 0) & (ds.field("head") == 0))
        for c, x in fig2_split(t, m, rev).items():
            v = x.groupby("prompt_id").ld_clean.mean()
            if len(v):
                lo, hi = ci(v)
                out.append(dict(model=m, step=load_spec(m).revision(rev).step, cond=c, n=len(v), C=v.mean(), lo=lo, hi=hi))
    save(pd.DataFrame(out).sort_values(["model", "step", "cond"]), "intact_contrast")


def _dla(m, rev, conds=("natural", "icl")):
    return ds.dataset(R / "dla" / "attribution" / m / rev / "float32" / "none" / "dla.parquet").to_table(
        columns=["prompt_id", "cond", "condition", "k", "layer", "head", "component", "ld", "total_ld"],
        filter=ds.field("condition").isin(list(conds)) & ds.field("k").isin([1, 2, 3])).to_pandas()


FINAL_REV = {"pythia-1.4b": "step143000", "olmo2-0425-1b": "stage1-step1907359-tokens4001B"}


def attribution():
    """Direct logit attribution at the final checkpoints. components: every component's mean contribution to C.
    writers: per head, attribution next to the ablation effect with its sign flipped (support = -delta), so that both are
    positive for a head that supports repetition. A direct writer has both >= 0.1 with the same sign and q < .05."""
    comp, heads_ = [], []

    def test(x):
        p = [wilcoxon(x[c].dropna()).pvalue if x[c].fillna(0).any() else 1.0 for c in x]
        return x.mean(), pd.Series(bh(np.array(p))[1], x.columns)
    for m, rev in FINAL_REV.items():
        t = _dla(m, rev)
        parts = fig2_split(t, m, rev)
        for c, x in parts.items():
            u = x.groupby(["component", "layer", "head", "prompt_id"], dropna=False).ld.mean().groupby(level=[0, 1, 2], dropna=False).mean()
            comp.append(u.rename("contribution").reset_index().assign(model=m, cond=c, n=x.prompt_id.nunique(),
                                                                      C=x.groupby("prompt_id").total_ld.mean().mean()))
        nul = _dla(m, rev, ("null",))
        nul = nul[(nul.component == "head") & (nul.cond == "raw64")].groupby(["layer", "head"]).ld.mean()
        for mode in ("mean", "zero"):
            a = ds.dataset(sorted((R / "ablation" / SETS / m / rev / f"float32-{mode}").glob("*/ablate.parquet")))
            a = a.to_table(columns=["prompt_id", "cond", "condition", "k", "layer", "head", "delta"],
                           filter=(ds.field("level") == "readout") & (ds.field("n_ablated") == 1) &
                           ds.field("condition").isin(["natural", "icl"]) & ds.field("k").isin([1, 2, 3])).to_pandas()
            for c, y in fig2_split(a, m, rev).items():
                x = parts[c]
                X = x[x.component == "head"].pivot_table(index="prompt_id", columns=["layer", "head"], values="ld")
                Y = -y.pivot_table(index="prompt_id", columns=["layer", "head"], values="delta")
                X.columns = pd.MultiIndex.from_tuples([(int(l), int(h)) for l, h in X.columns], names=["layer", "head"])
                (mx, qx), (my, qy) = test(X), test(Y[X.columns])
                d = pd.DataFrame(dict(attribution=mx, q_attribution=qx, support=my, q_support=qy)).reset_index()
                d["writer"] = ((qx < .05) & (qy < .05) & (np.sign(mx) == np.sign(my)) & (mx.abs() >= .1) & (my.abs() >= .1)).to_numpy()
                if c == "natural":
                    d["attribution_random_token"] = [nul.get((l, h), np.nan) for l, h in zip(d.layer, d["head"])]
                heads_.append(d.assign(model=m, cond=c, mode=mode))
    save(pd.concat(comp), "attribution_components")
    save(pd.concat(heads_), "attribution_heads")


def head_sets():
    """Sets of heads removed: outcome per held-out prompt, loss on held-out documents, contrast per prompt."""
    from repetition.collect import _prompts
    gen, ppl, tf = [], [], []
    for d in sorted((R / "ablation_sets" / SETS).glob("*/*/float32-*/topk-*")):
        if not (d / "gen.parquet").exists():
            continue
        m, rev, mode, block = d.parents[2].name, d.parents[1].name, d.parent.name.split("-")[1], d.name[5:]
        key = dict(model=m, step=load_spec(m).revision(rev).step, mode=mode, block=block)
        g = ds.dataset(d / "gen.parquet")
        c = ["set", "rep", "k_set", "cond", "prompt_id", "repeats", "gen_len"] + (["gen_ids"] if "gen_ids" in g.schema.names else [])
        g = g.to_table(columns=c).to_pandas()
        g["copied"] = -1
        if "gen_ids" in g:
            P, i = _prompts(m, "mp", 1000), g.cond == "icl"
            g.loc[i, "copied"] = [copied(x, P[int(p)]) for x, p in zip(g.gen_ids[i], g.prompt_id[i])]
            g = g.drop(columns="gen_ids")
        gen.append(flags(g, "repeats").assign(**key))
        p = pd.read_parquet(d / "ppl.parquet")
        p = p.groupby(["source", "set", "rep", "k_set"])[["nll_sum", "n_tok"]].sum().reset_index()
        ppl.append(p.assign(loss=p.nll_sum / p.n_tok, **key).drop(columns="nll_sum"))
        t = ds.dataset(d / "tf.parquet").to_table(columns=["set", "prompt_id", "delta", "region"], filter=(
            ds.field("condition") == "natural") & ds.field("k").isin([1, 2, 3]) & ds.field("set").isin(["top4", "top32"])).to_pandas()
        t = t[t.region.fillna("") == ""]
        tf.append(t.groupby(["set", "prompt_id"]).delta.mean().reset_index().assign(**key))
    save(pd.concat(gen), "head_sets")
    save(pd.concat(ppl), "head_sets_loss")
    save(pd.concat(tf), "head_sets_contrast")


def top_heads(n: int = 10):
    """The heads with the largest absolute effect per condition, final checkpoints, with bootstrap intervals over prompts."""
    w, out = pd.read_parquet(T / "head_effects.parquet").query("mode == 'mean'"), []
    for m, rev in FINAL_REV.items():
        x = w[(w.model == m) & (w.revision == rev)]
        top = {c: x.loc[x[f"mean_{c}"].abs().nlargest(n).index] for c in ("natural", "icl")}
        layers = sorted({int(l) for t in top.values() for l in t.layer})
        a = sorted((R / "ablation" / SETS / m / rev / "float32-mean").glob("*/ablate.parquet"))
        a = readouts(a, ["prompt_id", "cond", "condition", "k", "layer", "head", "delta"], (ds.field("level") == "readout") &
                     (ds.field("n_ablated") == 1) & ds.field("layer").isin(layers))
        for c, y in fig2_split(a, m, rev).items():
            for r in top[c].itertuples():
                v = y[(y.layer == r.layer) & (y["head"] == r.head)].groupby("prompt_id").delta.mean()
                lo, hi = ci(v, 10000)
                out.append(dict(model=m, cond=c, layer=r.layer, head=r.head, effect=v.mean(), lo=lo, hi=hi, q=getattr(r, f"q_{c}"),
                                n=len(v), category=r.category))
    save(pd.DataFrame(out), "top_heads")


def small_sets():
    """Small sets of heads removed: outcome per prompt, and loss per document."""
    f = T / "small_sets"
    c = ["model", "family", "test", "set", "rep", "k_set", "prompt_id", "loops", "outcome"]
    save(pd.concat([pd.read_parquet(x, columns=c) for x in sorted(f.glob("*.gen.parquet"))]), "small_sets")
    d = pd.concat([pd.read_parquet(x) for x in sorted(f.glob("*.loss.parquet"))])
    save(d.assign(loss=d.nll_sum / d.n_tok)[["model", "family", "set", "rep", "k_set", "heads", "doc", "loss"]], "small_sets_loss")


def attention():
    """Head-type scores, and the attention of generated tokens by token class (mean over all heads)."""
    f = R / "attention" / "attention"
    save(pd.concat([pd.read_parquet(x) for x in sorted(f.glob("*/*/float32-heads/heads.parquet"))]).drop(columns="dtype"), "head_types")
    d = pd.concat([ds.dataset(x).to_table(filter=(ds.field("layer") == -1) & (ds.field("head") == -1)).to_pandas()
                   for x in sorted(f.glob("*/*/float32-focus/summary.parquet"))])
    save(d[d.measure.str.startswith(("cls_", "ratio_"))].drop(columns=["dtype", "layer", "head"]), "attention_classes")


# ---------------------------------------------------------------- entropy, sampling, single-token test
def entropy():
    out = []
    for f in sorted((T / "entropy" / "forced").glob("*.parquet")):
        d = pd.read_parquet(f, columns=["model", "revision", "step", "prompt_id", "cond"] + [f"b{i}" for i in range(5)])
        m = pd.read_parquet(T / "entropy" / f"main_{d.model[0]}.parquet", columns=["revision", "cond", "prompt_id", "repeats"])
        ok = set(m[(m.cond == "icl") & m.repeats.astype(bool) & (m.revision == d.revision[0])].prompt_id)
        d["copied"] = (d.cond == "icl") & d.prompt_id.isin(ok)
        d = d[(d.cond == "raw64") | d.copied]
        out.append(d[d[["b1", "b2", "b3", "b4"]].notna().all(axis=1)].astype({f"b{i}": "float32" for i in range(5)}))
    save(pd.concat(out), "entropy_boxes")
    t = pd.read_parquet(T / "entropy" / "training_stats.parquet")
    save(t[t.model.isin(FINAL) & t.cond.isin(["raw64", "icl"]) & t.q.isin(["mean_all", "mean_rep"])], "entropy_training")


def sampling():
    save(pd.read_parquet(T / "start_hold.parquet"), "sampling_start_hold")
    for n, name in (("b1", "copy_survival"), ("b2", "entropy_predicts_copying"), ("b3", "staying_on_the_loop"),
                    ("c", "token_types"), ("e", "repetition_penalty")):
        save(pd.read_parquet(T / "token_scores" / f"stats_{n}.parquet"), f"sampling_{name}")


def single_token():
    """Single-token test: outcomes, and outcomes by type of the replaced token (4 copies in the context)."""
    save(pd.read_parquet(T / "perturb_stats.parquet"), "single_token")
    out = []
    for m, rev in FINAL_REV.items():
        d = pd.read_parquet(T / "perturb" / f"{m}@{rev}.parquet", columns=["prompt_id", "cond", "copies", "offset", "expected", "arm", "outcome"])
        s = pd.read_parquet(T / "token_scores" / f"{m}.parquet", columns=["prompt_id", "cond", "copies_before", "offset", "token_id", "token_type"])
        x = d[(d.arm == "changed") & (d.copies == 4)].merge(
            s[s.copies_before == 3].drop_duplicates(["prompt_id", "cond", "offset"]), on=["prompt_id", "cond", "offset"])
        x = x[x.token_id == x.expected]
        x["leaves"], x["new"] = ~x.outcome.isin(["same", "near"]), x.outcome == "new"
        for (c, t), g in x.groupby(["cond", "token_type"]):
            v = g.groupby("prompt_id")[["leaves", "new"]].mean()
            lo, hi = ci(v.leaves)
            out.append(dict(model=m, cond=c, token_type=t, n=len(v), leaves=v.leaves.mean(), lo=lo, hi=hi, new_loop=v.new.mean()))
    save(pd.DataFrame(out), "single_token_types")


ALL = dict(rates=rates, rows=rows, newline=newline, copy_lengths=copy_lengths, heads=heads, contrast=contrast,
           attribution=attribution, head_sets=head_sets, top_heads=top_heads, small_sets=small_sets, attention=attention, entropy=entropy, sampling=sampling,
           single_token=single_token)

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
