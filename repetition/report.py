"""Every number of the paper that comes from an experiment, computed from data/tables.

  python -m repetition.report        -> results.md   (about a minute on a laptop)

Rates are percentages; brackets are 95% intervals. Condition names in the tables: raw32 / raw64 = Natural with 32- / 64-token
prompts, icl = copying (the prompt is given twice).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from repetition.figures.style import FINAL, NAMES, ROOT, TABLES, step_label
from repetition.stats import mcnemar_exact, newcombe_paired

MODELS = ["pythia-1.4b", "olmo2-0425-1b", "olmo1b-0724", "pythia-70m"]
COND = {"raw32": "Natural-32", "raw64": "Natural-64", "icl": "Copying", "natural": "Natural"}
OUT: list[str] = []


def read(name: str) -> pd.DataFrame:
    return pd.read_parquet(TABLES / f"{name}.parquet")


def h(title: str, text: str = ""):
    OUT.append(f"\n## {title}\n" + (f"\n{text}\n" if text else ""))


def table(d: pd.DataFrame, title: str = ""):
    if title:
        OUT.append(f"\n**{title}**\n")
    f = lambda v: "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.1f}" if isinstance(v, float) else str(v)
    OUT.append("| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns))
    OUT.extend("| " + " | ".join(f(v) for v in r) + " |" for r in d.itertuples(index=False))


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def iv(x, lo, hi, d=1):
    return f"{100 * x:.{d}f} [{100 * lo:.{d}f}, {100 * hi:.{d}f}]"


def boot(v, n=10000, seed=0):
    """Mean over prompts with a percentile bootstrap interval."""
    v = np.asarray(v, float)
    b = v[np.random.default_rng(seed).integers(len(v), size=(n, len(v)))].mean(1)
    return v.mean(), *np.quantile(b, [.025, .975])


def is_final(d):
    return d.step == d.model.map(FINAL)


# ---------------------------------------------------------------- behaviour
def development():
    h("Repetition over training", "2000 prompts per checkpoint, 256 new tokens, greedy.")
    r = read("rates")
    r = r[(r.exp == "main") & r.model.isin(MODELS) & r.step.notna() & (r.revision != "main") & (r.decoding == "greedy")]
    p = r.pivot_table(index=["model", "step"], columns="cond", values="rate") * 100
    p["any"] = r[r.cond == "icl"].set_index(["model", "step"]).rate_any * 100
    p = p.reset_index().sort_values(["model", "step"], key=lambda c: c.map(MODELS.index) if c.name == "model" else c)
    table(pd.DataFrame({"Model": p.model.map(NAMES), "Step": p.step.map(step_label), "Natural-32": p.raw32, "Natural-64": p.raw64,
                        "Copying": p.icl, "Copying prompt, any loop": p["any"]}))
    d, out = read("main_rows"), []
    for m in MODELS[:3]:
        x = d[(d.model == m) & (d.step == FINAL[m]) & (d.revision != "main")]
        n = x[x.cond == "raw64"].set_index("prompt_id").repeats
        c = x[x.cond == "icl"].set_index("prompt_id").loc[n.index]
        out.append({"Model": NAMES[m], "The loop is the prompt": iv(*newcombe_paired(c.repeats.to_numpy(int), n.to_numpy(int))),
                    "Any loop": iv(*newcombe_paired(c.repeats_any.to_numpy(int), n.to_numpy(int)))})
    table(pd.DataFrame(out), "Copying minus Natural-64 at the final checkpoint, in points (same prompts)")


T1 = {"pythia-70m": "Pythia-70M", "pythia-1.4b": "Pythia-1.4B", "pythia-6.9b": "Pythia-6.9B", "olmo1b-0724": "OLMo-1B-0724",
      "olmo2-0425-1b": "OLMo-2-1B", "olmo2-1124-7b": "OLMo-2-7B", "llama32-1b": "Llama-3.2-1B", "apertus-8b": "Apertus-8B"}
START_TOKEN = {"llama32-1b", "apertus-8b"}           # models whose tokenizer adds a start-of-text token by default


def final_models():
    h("Final models", "1000 prompts, 1000 new tokens, greedy. Every model is run as its tokenizer does by default; the last "
      "column is copying with the other setting of the start-of-text token.")
    r = read("rates").query("exp == 'table1'").set_index(["model", "cond"])
    d = read("rows_1000_tokens").query("exp == 'table1' and cond == 'raw64' and repeats")
    out, loops = [], []
    q = lambda x: "{:.0f} [{:.0f}–{:.0f}]".format(*x.quantile([.5, .25, .75]))
    for m, name in T1.items():
        a, b = (f"{m}-bos", m) if m in START_TOKEN else (m, f"{m}-bos")
        c = {COND[k]: iv(*r.loc[(a, k), ["rate", "lo", "hi"]]) for k in ("raw32", "raw64", "icl")}
        out.append({"Model": name, "Start token": "yes" if m in START_TOKEN else "no", **c, "Copying prompt, any loop":
                    pct(r.loc[(a, "icl"), "rate_any"]), "Copying, other setting": pct(r.loc[(b, "icl"), "rate"]) if (b, "icl") in r.index else "–"})
        x = d[d.model == a]
        loops.append({"Model": name, "Loops": len(x), "Cycle length": q(x.period), "Onset": q(x.onset), "Copies": q(x.n_copies)})
    table(pd.DataFrame(out))
    table(pd.DataFrame(loops), "Natural-64 loops: median [quartiles], in tokens")


DEC = [("greedy", "Greedy"), ("sample-T1-p0.5-k0", "Top-p 0.5"), ("sample-T1-p0.9-k0", "Top-p 0.9"), ("sample-T1-p1-k0", "Top-p 1.0"),
       ("greedy-rp1.2", "Repetition penalty 1.2"), ("greedy-nr3", "No repeated 3-gram")]
DEC_REV = {"pythia-1.4b": "step143000", "olmo2-0425-1b": "stage1-step1907359-tokens4001B", "olmo1b-0724": "main"}


def decoding():
    h("Decoding", "Final checkpoints, 1000 prompts, 256 new tokens; Natural-64 / copying. Sampling: mean of 3 seeds.")
    r = read("rates").query("exp == 'decoding'")
    r = r.assign(arm=r.decoding.str.replace(r"-s\d$", "", regex=True))
    out = []
    for a, name in DEC:
        row = {"Decoding": name}
        for m, rev in DEC_REV.items():
            x = r[(r.arm == a) & (r.model == m) & (r.revision == rev)].groupby("cond").rate.mean()
            row[NAMES[m]] = f"{pct(x['raw64'])} / {pct(x['icl'])}"
        out.append(row)
    table(pd.DataFrame(out))


def length():
    h("Generation length", "Rates after 256 and 1000 new tokens on the same 1000 prompts.")
    k = ["model", "revision", "cond", "prompt_id"]
    a = read("development_rows").set_index(k).repeats
    b = read("rows_1000_tokens")
    b = b[b.model.isin(MODELS)].assign(revision=lambda x: x.revision.where(~((x.model == "olmo1b-0724") & (x.revision == "main")),
                                                                        "step1454000-tokens3048B")).set_index(k).repeats
    d = pd.concat([a.rename("short"), b.rename("long")], axis=1, join="inner").reset_index()
    out = []
    for (m, rev), x in d.groupby(["model", "revision"]):
        n, c = x[x.cond == "raw64"], x[x.cond == "icl"]
        out.append({"Model": NAMES[m], "Checkpoint": rev, "Natural-64, 256": pct(n.short.mean()), "1000": pct(n.long.mean()),
                    "Change": iv(*newcombe_paired(n.long.to_numpy(int), n.short.to_numpy(int))),
                    "Copying, 256": pct(c.short.mean()), "Copying, 1000": pct(c.long.mean())})
    table(pd.DataFrame(out))


def newlines():
    h("Removing newlines", "Change in points when newlines are removed from the prompt, same 1000 prompts. q: Benjamini-Hochberg.")
    d = read("newline_tests").query("criterion == 'copy' and subset == 'all'")
    out = []
    for (m, rev), x in d.groupby(["model", "revision"]):
        x = x.set_index("pair")
        out.append({"Model": NAMES[m], "Checkpoint": rev, **{n: f"{iv(*x.loc[p, ['nonl_minus_orig', 'lo', 'hi']])}, q = {x.loc[p, 'q_bh']:.2g}"
                                                              for p, n in (("natural", "Natural-64"), ("icl", "Copying"))}})
    table(pd.DataFrame(out))


def initialisation():
    h("Random initialisations", "Natural-64 looping at step 0 over random seeds; no seed copies.")
    r = read("rates").query("exp == 'init_seeds'")
    r = r.assign(scheme=r.revision.str.extract(r"(\w+)$")[0].map({"orig": "Pythia's own", "hf": "Hugging Face default"}))
    out = []
    for (m, s), x in r[r.cond == "raw64"].groupby(["model", "scheme"]):
        v = 100 * x.rate
        out.append({"Size": m[7:].upper(), "Scheme": s, "Seeds": len(v), "Mean": v.mean(), "SD": v.std(), "Range": f"{v.min():.1f}–{v.max():.1f}",
                    "Largest copying rate": 100 * r[(r.model == m) & (r.cond == "icl")].rate.max()})
    table(pd.DataFrame(out))


# ---------------------------------------------------------------- heads
def single_heads():
    h("Heads with an effect", "One head removed at a time. An effect: q < .05 and |mean change of C| >= 0.1 nats. Copying is not "
      "tested (n.t.) where the model copies fewer than 50 prompts.")
    w = read("head_effects")
    for mode in ("mean", "zero"):
        out = []
        for m in MODELS:
            for s, x in w[(w["mode"] == mode) & (w.model == m)].groupby("step"):
                c, t = x.category.value_counts(), bool(x.icl_tested.any())
                g = lambda k: int(c.get(k, 0))
                out.append({"Model": NAMES[m], "Step": step_label(s), "Prompts, Natural / copying": f"{int(x.n_natural.max())} / " + (str(int(x.n_icl.max())) if t else "n.t."),
                            "Both": g("shared"), "Mainly copying": g("icl") if t else "n.t.", "Mainly Natural": g("natural"), "Opposite": g("opposite"),
                            "Copying, support / suppress": f"{int((x.passes_icl & (x.mean_icl < 0)).sum())} / {int((x.passes_icl & (x.mean_icl > 0)).sum())}" if t else "n.t.",
                            "Rank correlation": f"{x.mean_natural.corr(x.mean_icl, method='spearman'):.2f}" if t else "n.t."})
        table(pd.DataFrame(out), f"{mode.capitalize()} ablation")
    out, k = [], ["layer", "head"]
    for (m, s), x in w[w["mode"].isin(["mean", "zero"]) & (w.step > 0)].groupby(["model", "step"]):
        a, b = (x[x["mode"] == z].set_index(k) for z in ("mean", "zero"))
        if len(a) and len(b):
            b = b.loc[a.index]
            p, q = a.category != "none", b.category != "none"
            r = lambda c: f"{a[c].corr(b[c]):.2f}" if a[c].notna().any() else "n.t."
            out.append({"Model": NAMES[m], "Step": step_label(s), "Mean": int(p.sum()), "Zero": int(q.sum()), "Both": int((p & q).sum()),
                        "Same category": int((p & (a.category == b.category)).sum()), "r, Natural": r("mean_natural"), "r, copying": r("mean_icl")})
    table(pd.DataFrame(out), "Mean against zero ablation: heads with an effect, and correlation of the effects over all heads")
    c = read("intact_contrast")
    c = c[is_final(c)]
    table(pd.DataFrame([{"Model": NAMES[m], **{COND[k] if k in COND else k: f"{y.C:.2f} [{y.lo:.2f}, {y.hi:.2f}] (n = {y.n})"
                                              for k, y in x.set_index("cond")[::-1].iterrows()}} for m, x in c.groupby("model")]),
          "Contrast C of the intact model, final checkpoints (nats)")


def relative_threshold():
    h("Heads with an effect, threshold relative to C", "Mean ablation, q < .05 and |mean change of C| of at least 3% or 5% of the intact "
      "model's C in that condition and checkpoint, instead of 0.1 nats. Both / mainly copying / mainly Natural.")
    w = read("head_effects").query("mode == 'mean'")
    C, out = read("intact_contrast").set_index(["model", "step", "cond"]).C, []
    for m in MODELS:
        for s, x in w[w.model == m].groupby("step"):
            row, t = {"Model": NAMES[m], "Step": step_label(s)}, bool(x.icl_tested.any())
            for share in (.05, .03):
                n, i = ((x[f"q_{c}"] < .05) & (x[f"mean_{c}"].abs() >= share * C.get((m, s, c), np.nan)) for c in ("natural", "icl"))
                same = np.sign(x.mean_natural) == np.sign(x.mean_icl)
                row[f"{share:.0%} of C"] = f"{(n & i & same).sum()} / {(i & ~n).sum()} / {(n & ~i).sum()}" if t else f"n.t. / n.t. / {n.sum()}"
            out.append(row)
    table(pd.DataFrame(out))


def top_heads():
    h("The ten strongest heads", "Largest absolute effects on C, final checkpoints, mean ablation (nats); a negative effect means that the "
      "head supports repetition. Bootstrap intervals over prompts.")
    d = read("top_heads")
    f = lambda x: [f"L{r.layer}H{r.head}: {r.effect:+.2f} [{r.lo:.2f}, {r.hi:.2f}], q = {r.q:.0e}" for r in x.itertuples()]
    for m, x in sorted(d.groupby("model"), key=lambda g: MODELS.index(g[0])):
        n, c = x[x.cond == "natural"], x[x.cond == "icl"]
        table(pd.DataFrame({"Natural": f(n), "Copying": f(c)}), f"{NAMES[m]} (Natural: {n.n.iloc[0]} prompts, copying: {c.n.iloc[0]})")


SIZES = (1, 2, 4, 8, 16, 32, 43, 64, 128)


def head_sets():
    h("Removing sets of heads", "Heads ranked by their effect on one half of the prompts and removed together; rates on 500 prompts of "
      "the other half. Each cell: rate, then the rate with random sets of the same size (any layer / same layers).")
    d, loss = read("head_sets"), read("head_sets_loss").query("source == 'test512'")
    title = {"natural_mean": "ranked by Natural effect", "natural_olmo2": "ranked by Natural effect", "natural_zero": "ranked by Natural effect",
             "natural_zero_large": "ranked by Natural effect", "over_training": "ranked by copying effect", "copying_zero": "ranked by copying effect",
             "copying_zero_large": "ranked by copying effect", "copying_olmo2": "ranked by copying effect", "copying_olmo2_large": "ranked by copying effect"}
    for (m, mode, b), x in d[is_final(d)].groupby(["model", "mode", "block"]):
        out, r = [], x.groupby(["cond", "set"]).repeats.mean()
        ks = [k for k in SIZES if f"top{k}" in set(x.set)]
        for c in ("raw32", "raw64", "icl"):
            y = x[x.cond == c]
            z = y[y.set == "none"].set_index("prompt_id").repeats.astype(int)
            row = {"": COND[c], "Intact": pct(r[c, "none"])}
            for k in ks:
                t = y[y.set == f"top{k}"].set_index("prompt_id").repeats.astype(int).loc[z.index]
                o = [pct(r[c, s]) for s in (f"random{k}", f"random_lm{k}") if (c, s) in r]
                row[f"Top {k}"] = f"{pct(t.mean())} ({' / '.join(o)}), p = {mcnemar_exact(z.to_numpy(), t.to_numpy())[2]:.1g}"
            out.append(row)
        l = loss[is_final(loss) & (loss.model == m) & (loss["mode"] == mode) & (loss.block == b)].groupby("set").loss.mean()
        out.append({"": "Loss on held-out text", "Intact": f"{l['none']:.2f}", **{f"Top {k}": f"{l[f'top{k}']:.2f}" for k in ks}})
        table(pd.DataFrame(out), f"{NAMES[m]}, {mode} ablation, {title[b]} ({b})")


def reliance():
    h("Does Natural repetition come to depend on copying heads?", "Natural-64 looping without the top 32 copying heads of each checkpoint "
      "(mean ablation), against 32 random heads of the same layers (3 sets). Gap = random - top 32.")
    d = read("head_sets").query("block == 'over_training' and cond == 'raw64'")
    con = read("head_sets_contrast").query("block == 'over_training' and set == 'top32'")
    out, ends = [], []
    for m in MODELS[:2]:
        gap, drop, dc = {}, {}, {}
        for s, x in d[d.model == m].groupby("step"):
            v = lambda n: x[x.set == n].groupby("prompt_id").repeats.mean()
            a, t, r = v("none"), v("top32"), v("random_lm32")
            gap[s], drop[s] = r - t, a - t
            dc[s] = con[(con.model == m) & (con.step == s)].set_index("prompt_id").delta
            out.append({"Model": NAMES[m], "Step": step_label(s), "Intact": pct(a.mean()), "Top 32 removed": pct(t.mean()),
                        "Random removed": pct(r.mean()), "Gap": iv(*boot(gap[s]))})
        a, z = min(gap), max(gap)
        c = boot((dc[z] - dc[a]).dropna())
        ends.append({"Model": NAMES[m], "Growth of the gap": iv(*boot(gap[z] - gap[a])), "Growth of the drop from the intact model": iv(*boot(drop[z] - drop[a])),
                     "Change of the effect on C (nats)": f"{c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]"})
    table(pd.DataFrame(out))
    table(pd.DataFrame(ends), "From step 1K to the final checkpoint")


FAMILY = {"copying": "copying", "natural": "Natural", "suppress": "suppressing"}


def _against_random(d, col):
    """Per set size of one family: rates or losses (intact, top, random, range over the random draws) and paired differences."""
    w = d.pivot_table(index="prompt_id", columns=["set", "rep"], values=col, aggfunc="first").astype(float)
    for k in sorted(set(d.k_set) - {0}):
        r = w[f"random_lm{k}"]
        a, t, m = w["none"][0], w[f"top{k}"][0], r.mean(axis=1)
        yield k, dict(intact=a.mean(), top=t.mean(), random=m.mean(), lo=r.mean().min(), hi=r.mean().max(),
                      over_intact=boot(t - a), over_random=boot(t - m), n=len(w))


def small_sets():
    h("Small sets of heads: is it the same loop?", "Final checkpoints, mean ablation, 500 prompts not used for the ranking. Random: 10 sets with "
      "the same number of heads per layer (range over sets). Same loop: the intact model's loop (for copying: the prompt), from any "
      "starting point, with at most 10% of the tokens different.")
    d = read("small_sets")
    d = d.assign(same=d.outcome.isin(["same", "near"]), other=d.outcome == "new", exact=d.outcome == "same")
    loss = read("small_sets_loss").rename(columns={"doc": "prompt_id"})
    fams = [(m, f) for m in MODELS[:2] for f in FAMILY]
    part = {k: x for k, x in d.groupby(["model", "family"])}
    title = {"matched": "Natural prompts, two copies of the loop already in the context", "copying": "Copied prompts (two copies are in the prompt)",
             "natural": "Natural prompts, free generation"}
    for test, name in title.items():
        out = []
        for m, f in fams:
            x = part[m, f]
            b = x[(x.set == "none") & (x.test == ("copying" if test == "copying" else "natural"))]
            keep = set(b[b.exact if test == "copying" else b.loops].prompt_id)
            x = x[(x.test == test) & x.prompt_id.isin(keep)]
            other = x.groupby("set").other.mean()
            for k, r in _against_random(x, "same"):
                out.append({"Model": NAMES[m], "Heads removed": f"top {k} {FAMILY[f]}", "n": r["n"], "Same loop, intact": pct(r["intact"]),
                            "Removed": pct(r["top"]), "Random": f"{pct(r['random'])} ({pct(r['lo'])}–{pct(r['hi'])})",
                            "Removed - random": iv(*r["over_random"]), "Other loop, removed": pct(other[f"top{k}"]),
                            "No loop, removed": pct(abs(1 - r["top"] - other[f"top{k}"]))})
        table(pd.DataFrame(out), name)
    h("Small sets of heads: rates and loss", "Same sets, all 500 prompts. Each cell: heads removed / random sets. Loss: nats per token on 200 "
      "MiniPile test documents (first 512 tokens).")
    rates, change = [], []
    for m, f in fams:
        x, l = part[m, f], loss[(loss.model == m) & (loss.family == f)]
        n, c = x[x.test == "natural"], x[x.test == "copying"]
        R = [dict(_against_random(*a)) for a in ((n, "loops"), (c, "exact"), (c, "loops"), (l, "loss"))]
        if f == "copying":
            rates.append({"Model": NAMES[m], "Heads removed": "none", **{t: pct(r[2]["intact"]) for t, r in zip(("Natural-64 loops", "Copied", "Copying prompt, any loop"), R)},
                          "Loss": f"{R[3][2]['intact']:.3f}"})
        for k in R[0]:
            p = lambda r: f"{pct(r[k]['top'])} / {pct(r[k]['random'])}"
            rates.append({"Model": NAMES[m], "Heads removed": f"top {k} {FAMILY[f]}", "Natural-64 loops": p(R[0]), "Copied": p(R[1]),
                          "Copying prompt, any loop": p(R[2]), "Loss": f"{R[3][k]['top']:.3f} / {R[3][k]['random']:.3f}"})
            if f == "suppress":
                q = R[3][k]["over_random"]
                change.append({"Model": NAMES[m], "Suppressing heads removed": f"top {k}" + (" (all)" if k == max(R[0]) else ""),
                               "Natural looping, over intact": iv(*R[0][k]["over_intact"]), "over random": iv(*R[0][k]["over_random"]),
                               "Copied, over intact": iv(*R[1][k]["over_intact"]), "Loss, over random": f"{q[0]:+.3f} [{q[1]:.3f}, {q[2]:.3f}]"})
    table(pd.DataFrame(rates))
    table(pd.DataFrame(change), "Removing the suppressing heads: paired differences (points; loss in nats)")
    t = loss[(loss.rep == 0) & loss.set.str.startswith("top")].drop_duplicates(["model", "family", "set"])
    name = lambda s: ", ".join(f"L{a}H{b}" for a, b in json.loads(s))
    table(pd.DataFrame([{"Model": NAMES[r.model], "Set": f"top {r.k_set} {FAMILY[r.family]}", "Heads": name(r.heads)} for r in t.itertuples()]), "Heads in each set")


def head_types():
    h("Head types", "Scores on repeated random tokens. Induction head: score of at least 0.3.")
    t = read("head_types").query("set == 'rand'")
    i = t[(t.score == "induction") & (t["mean"] >= .3)].groupby(["model", "step"]).size().rename("n")
    i = i.reindex(pd.MultiIndex.from_frame(t[["model", "step"]].drop_duplicates()), fill_value=0).reset_index().sort_values(["model", "step"], key=lambda c: c if c.name == "model" else c.astype(int))
    table(pd.DataFrame({"Model": i.model.map(NAMES), "Step": i.step.map(step_label), "Induction heads": i.n}))
    w = read("head_effects").query("mode == 'mean'")
    p = t.pivot(index=["model", "step", "layer", "head"], columns="score", values="mean").reset_index()
    y = w[is_final(w)].merge(p, on=["model", "step", "layer", "head"])
    for m in MODELS[:2]:
        x = y[y.model == m]
        s = x[(x.category == "shared") & (x.induction >= .3)]
        OUT.append(f"\n{NAMES[m]}, final: {len(s)} of the {(x.category == 'shared').sum()} shared heads are induction heads "
                   f"({', '.join(f'L{l}H{k}' for l, k in zip(s.layer, s['head']))}).")
        x = x.assign(a=x.mean_icl.abs() + x.mean_natural.abs()).nlargest(8, "a")
        table(pd.DataFrame({"Head": [f"L{l}H{k}" for l, k in zip(x.layer, x["head"])], "Induction": x.induction.round(2).map("{:.2f}".format),
                            "Previous token": x.prev_token.map("{:.2f}".format), "Natural effect": x.mean_natural.map("{:+.2f}".format),
                            "Copying effect": x.mean_icl.map("{:+.2f}".format)}), "Largest effects")


def attribution():
    h("Direct logit attribution", "Final checkpoints. Support = effect of removing the head (mean ablation) with its sign flipped, so attribution "
      "and support are both positive for a head that supports repetition. Direct writer: both at least 0.1 nats, same sign, q < .05.")
    d = read("attribution_heads").query("mode == 'mean'")
    for (m, c), x in sorted(d.groupby(["model", "cond"]), key=lambda g: (MODELS.index(g[0][0]), g[0][1] == "icl")):
        L = x.layer.max() + 1
        late = x.layer >= L - L // 4
        rho = [x[k].attribution.corr(x[k].support, method="spearman") for k in (late, ~late)]
        w = x[x.writer].sort_values("attribution", key=abs, ascending=False)
        o = {"Head": [f"L{l}H{k}" for l, k in zip(w.layer, w["head"])], "Attribution": w.attribution.map("{:+.2f}".format), "Support": w.support.map("{:+.2f}".format)}
        if c == "natural":
            o["Attribution to a random token"] = w.attribution_random_token.map("{:+.2f}".format)
        table(pd.DataFrame(o), f"{NAMES[m]}, {COND[c]}: {len(w)} writers; rank correlation of attribution and support "
                               f"{rho[0]:.2f} in the last quarter of the layers, {rho[1]:.2f} in the others")
    c, out = read("attribution_components"), []
    for (m, k), x in sorted(c.groupby(["model", "cond"]), key=lambda g: (MODELS.index(g[0][0]), g[0][1] == "icl")):
        s, g = x.groupby("component").contribution.sum(), lambda n: x[x.component == n].contribution.abs().max()
        out.append({"Model": NAMES[m], "Condition": COND[k], "C": round(x.C.iloc[0], 2), "All heads": round(s["head"], 2), "All MLPs": round(s["mlp"], 2),
                    "Rest (biases, embedding)": round(s.drop(["head", "mlp"]).sum(), 2), "Largest head": round(g("head"), 2), "Largest MLP": round(g("mlp"), 2)})
    table(pd.DataFrame(out).astype({k: str for k in ("C", "All heads", "All MLPs", "Rest (biases, embedding)", "Largest head", "Largest MLP")}),
          "Share of the contrast (nats)")


def attention_classes():
    h("Attention to content words", "Copying minus Natural-64 in points of attention, mean over all heads, same prompts.")
    d = read("attention_classes").query("cond == 'icl-raw64' and measure == 'cls_content' and qset in ('gen', 'loop')")
    out = []
    for (m, s), x in d.groupby(["model", "step"]):
        a, b = x[(x.qset == "gen") & (x.sel == "all")], x[(x.qset == "loop") & (x.sel == "both_rep")]
        out.append({"Model": NAMES[m], "Step": step_label(s), "All prompts": iv(*a[["mean", "lo", "hi"]].iloc[0]) if len(a) else "–",
                    "Loops, both conditions repeat": iv(*b[["mean", "lo", "hi"]].iloc[0]) + f" (n = {b.n.iloc[0]})" if len(b) else "–"})
    table(pd.DataFrame(out))


# ---------------------------------------------------------------- entropy, sampling
def entropy():
    h("Entropy", "Nats. Entropy at the first token of the next copy, by copies in the context: mean (SD).")
    d = read("entropy_boxes")
    out = []
    for m in MODELS:
        for c in ("raw64", "icl"):
            x = d[(d.model == m) & (d.step == FINAL[m]) & (d.cond == c)]
            out.append({"Model": NAMES[m], "Condition": COND[c], "n": len(x), **{str(i): f"{x[f'b{i}'].mean():.2f} ({x[f'b{i}'].std():.2f})" if x[f"b{i}"].notna().any() else "–" for i in range(5)}})
    table(pd.DataFrame(out))
    t = read("entropy_training")
    t = t[is_final(t) & (t.revision != "main") & (t.q == np.where(t.group == "no loop", "mean_all", "mean_rep"))].set_index(["model", "cond", "group"])
    f = lambda k: "{:.2f} [{:.2f}, {:.2f}]".format(*t.loc[k, ["mean", "lo", "hi"]]) if k in t.index else "–"
    table(pd.DataFrame([{"Model": NAMES[m], "Natural, loop": f((m, "raw64", "repeats")), "Natural, no loop": f((m, "raw64", "no loop")),
                         "Copied": f((m, "icl", "repeats")), "Copying prompt, other loop": f((m, "icl", "other loop"))} for m in MODELS]),
          "Mean over the generation, final checkpoints (loops: from the second copy onward)")


def sampling():
    h("Starting and staying in a repetition under sampling", "Final checkpoints, 1000 prompts, 3 seeds.")
    d = read("sampling_start_hold")
    d = d[d.revision == d.model.map(DEC_REV)].set_index(["model", "arm", "cond", "measure"]).rate
    R = [("raw64", "started2_16", "Natural: reaches 2 copies (at least 16 tokens)"), ("raw64", "held2_16", "Natural: of those, still looping at the end"),
         ("icl", "first", "Copying: first token right"), ("icl", "copy1", "Copying: one full copy"), ("icl", "full", "Copying: exact to the end")]
    table(pd.DataFrame([{"Greedy / top-p 0.5 / 0.9 / 1.0": n, **{NAMES[m]: " / ".join(pct(d[m, a, c, k]) for a, _ in DEC[:4]) for m in DEC_REV}} for c, k, n in R]))
    b = read("sampling_staying_on_the_loop").query("ahead == '64 tokens' and copies == 4 and period == '16-50'")
    b, out = b.set_index(["q", "cond", "model"]), []
    for q, qn in (("q50", "0.5"), ("q90", "0.9"), ("p_tok", "1.0")):
        for c, cn in (("Natural", "Natural"), ("ICL copied", "Copied prompts"), ("Natural - ICL copied", "Difference")):
            out.append({"Top-p": qn, "": cn, **{NAMES[m]: iv(*b.loc[(q, c, m), ["value", "lo", "hi"]], 0) for m in MODELS if (q, c, m) in b.index}})
    table(pd.DataFrame(out), "Probability of staying on the loop for the next 64 tokens, after 4 copies, cycles of 16–50 tokens")
    a = read("sampling_entropy_predicts_copying")
    table(pd.DataFrame({"Model": a.model.map(NAMES), "Predictor": a.predictor, "Among": a.among, "AUC": [f"{x:.2f} [{l:.2f}, {u:.2f}]" for x, l, u in zip(a.auc, a.lo, a.hi)]}),
          "Does entropy predict which prompts are copied at top-p 0.9?")
    c = read("sampling_token_types").query("dev == '1-q90'")
    out = []
    for (co, t), x in c[c.cond != "ICL all"].groupby(["cond", "type"]):
        for k in ("all", "word starts"):
            y = x[x.tokens == k].set_index("model")
            if len(y):
                out.append({"Condition": co.replace("ICL copied", "Copied prompts"), "Token type": t, "Tokens": k,
                            **{NAMES[m]: "{:.2f} [{:.2f}, {:.2f}]".format(*y.loc[m, ["ratio", "lo", "hi"]]) if m in y.index else "–" for m in MODELS}})
    table(pd.DataFrame(out), "Where models leave the loop: share of the deviation probability (top-p 0.9) / share of the positions")


def single_token():
    h("Changing a single token inside a repetition", "One token replaced after 2, 4 or 8 copies, then 512 greedy tokens. % of changed loops.")
    d = read("single_token").query("arm == 'changed'")
    table(pd.DataFrame([{"Model": NAMES[x.model], "Step": step_label(x.step), "Condition": COND[x.cond], "Copies": x.copies, "n": x.n,
                         "Same loop": pct(x.same, 0), "Near copy": pct(x.near, 0), "Returns": iv(1 - x.leaves, 1 - x.leaves_hi, 1 - x.leaves_lo, 0),
                         "New loop": pct(x.new, 0), "No loop": pct(x.none, 0), "Text ends": pct(x.ended, 0)} for x in d.itertuples()]))
    t = read("single_token_types").query("token_type in ('function', 'content')")
    table(pd.DataFrame([{"Model": NAMES[x.model], "Condition": COND[x.cond], "Replaced token": x.token_type, "n": x.n, "Does not return": iv(x.leaves, x.lo, x.hi, 0),
                         "Enters a new loop": pct(x.new_loop, 0)} for x in t.itertuples()]), "By type of the replaced token, after 4 copies")


def copy_length():
    h("Tokens copied before the first error", "Copying prompts, greedy, 256 new tokens.")
    d = read("copy_lengths")
    out = [{"Model": NAMES[m], "Step": step_label(s), "Copying rate": 100 * x.repeats.mean(), "Wrong at the first token": 100 * (x.copied == 0).mean(),
            "At least one full copy": 100 * (x.copied >= x.prompt_len).mean(), "Median tokens": x.copied.median(), "Mean tokens": x.copied.mean()}
           for (m, s), x in d.groupby(["model", "step"])]
    table(pd.DataFrame(out))
    g = read("head_sets").query("block == 'over_training' and cond == 'icl' and set in ('none', 'top4', 'top32')")
    g = g[is_final(g)]
    table(pd.DataFrame([{"Model": NAMES[m], "Heads removed": {"none": "none", "top4": "top 4", "top32": "top 32"}[s], "Copying rate": 100 * x.repeats.mean(),
                         "Wrong at the first token": 100 * (x.copied == 0).mean()} for (m, s), x in g.groupby(["model", "set"])]), "Without the strongest copying heads (mean ablation)")


SECTIONS = [development, final_models, decoding, length, newlines, initialisation, single_heads, relative_threshold, top_heads, head_sets, small_sets, reliance, head_types, attribution,
            attention_classes, entropy, sampling, single_token, copy_length]


def main():
    OUT.clear()
    OUT.append("# Results\n\nWritten by `python -m repetition.report` from `data/tables`.")
    for s in SECTIONS:
        s()
    (ROOT / "results.md").write_text("\n".join(OUT) + "\n")
    print(f"wrote {ROOT / 'results.md'}")


if __name__ == "__main__":
    main()
