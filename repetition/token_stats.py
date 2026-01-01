"""Statistics on the token-level loop scores. CPU.

  b1  probability that sampling copies the prompt exactly for t tokens, predicted from the scores and observed
  b2  does entropy predict which prompts are copied under sampling (AUC)
  b3  probability of staying on a running loop for the next 64 tokens or 2 cycles, by number of copies in the context
  c   at which token types the model is likely to leave the loop
  e   how often the loop's token stays on top under a repetition penalty of 1.2

  python -m repetition.token_stats           -> tables/token_scores/stats_{b1,b2,b3,c,e}.parquet, checks and rules printed

A claim about a token type needs the same direction in all three 1B models; Pythia-70M is reported only."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from repetition.token_scores import OUT, SRC, TYPES

RULE_MODELS = ["pythia-1.4b", "olmo2-0425-1b", "olmo1b-0724"]
QS, NB, MIN_PROMPTS = ("q50", "q90", "p_tok"), 2000, 50
T = OUT.parent


def ci(fn, n, nb=NB, seed=0):
    """Percentile interval of fn(index array) under resampling of n prompts."""
    rng = np.random.default_rng(seed)
    v = np.array([fn(rng.integers(n, size=n)) for _ in range(nb)])
    return tuple(np.nanpercentile(v, [2.5, 97.5]))


def auc(y, s):
    y = np.asarray(y, bool)
    a, b = y.sum(), (~y).sum()
    return (rankdata(s)[y].sum() - a * (a + 1) / 2) / (a * b) if a and b else np.nan


def groups(d):
    return [("Natural", d[d.cond == "raw64"]), ("ICL copied", d[(d.cond == "icl") & d.copied]), ("ICL all", d[d.cond == "icl"])]


def ahead(g, copies: int, q: str, tokens: int | None):
    """Per prompt: product of q over the `tokens` tokens (None = 2 cycles) that follow the given number of copies."""
    s = g[(g.copies_before >= copies)]
    k = s.pos - s.groupby("prompt_id").pos.transform("min")
    s = s[k < (tokens if tokens else 2 * s.cycle_len)]
    r = s.groupby("prompt_id").agg(h=(q, "prod"), n=(q, "size"), period=("cycle_len", "first"))
    return r[r.n == (tokens if tokens else 2 * r.period)]


def b1(m, d):
    icl = d[(d.cond == "icl") & (d.pos >= 0) & (d.pos < 256)].sort_values(["prompt_id", "pos"])
    sh = pd.read_parquet(T / "start_hold_rows.parquet", columns=["model", "revision", "arm", "cond", "prompt_id", "copied"])
    sh = sh[(sh.model == m) & (sh.revision == SRC[m][1]) & (sh.cond == "icl")]
    out = []
    for q, arm in zip(QS, ("p0.5", "p0.9", "p1")):
        S = np.cumprod(icl[q].to_numpy(float).reshape(-1, 256), 1)
        o = sh[sh.arm == f"sample-T1-{arm}-k0"].copied
        for t in (1, 32, 64, 128, 256):
            v = S[:, t - 1]
            lo, hi = ci(lambda i: v[i].mean(), len(v))
            out.append(dict(model=m, arm=arm, t=t, predicted=v.mean(), lo=lo, hi=hi, observed=(o >= t).mean() if len(o) else np.nan,
                            n_obs=len(o)))
    return out


def b2(m, d):
    sh = pd.read_parquet(T / "start_hold_rows.parquet", columns=["model", "revision", "arm", "cond", "prompt_id", "first", "full"])
    sh = sh[(sh.model == m) & (sh.revision == SRC[m][1]) & (sh.cond == "icl") & (sh.arm == "sample-T1-p0.9-k0")]
    if sh.empty:
        return []
    g = d[(d.cond == "icl") & (d.pos >= 0) & (d.copies_before == 2)]
    x = pd.DataFrame({"first-token entropy": g[g.pos == 0].set_index("prompt_id").entropy,
                      "mean entropy, first copy": g.groupby("prompt_id").entropy.mean()})
    out = []
    for name in x:
        for among, y in (("all samples", sh), ("first token right", sh[sh["first"] == 1])):
            z = [(k.full.to_numpy(), np.full(len(k), -x[name][p])) for p, k in y.groupby("prompt_id")]
            f = lambda i: auc(np.concatenate([z[j][0] for j in i]), np.concatenate([z[j][1] for j in i]))
            lo, hi = ci(f, len(z), 500)
            out.append(dict(model=m, predictor=name, among=among, auc=f(range(len(z))), lo=lo, hi=hi, n_prompts=len(z),
                            n_copied=int(y.full.sum())))
    return out


def b3(m, d):
    out = []
    G = dict(groups(d))
    for q in QS:
        for c in (1, 2, 3, 4):
            for tk, name in ((64, "64 tokens"), (None, "2 cycles")):
                H = {}
                for g, x in G.items():
                    h = ahead(x, c, q, tk)
                    H[g] = {"16-50": h[h.period.between(16, 50)].h.to_numpy(float), "any": h.h.to_numpy(float)}
                    for per, v in H[g].items():
                        if len(v):
                            lo, hi = ci(lambda i: v[i].mean(), len(v))
                            out.append(dict(model=m, q=q, copies=c, ahead=name, cond=g, period=per, value=v.mean(), lo=lo, hi=hi,
                                            median=np.median(v), n=len(v)))
                for g in ("ICL copied", "ICL all"):
                    a, b = H["Natural"]["16-50"], H[g]["16-50"]
                    rng = np.random.default_rng(1)
                    v = [a[rng.integers(len(a), size=len(a))].mean() - b[rng.integers(len(b), size=len(b))].mean() for _ in range(NB)]
                    lo, hi = np.percentile(v, [2.5, 97.5])
                    out.append(dict(model=m, q=q, copies=c, ahead=name, cond=f"Natural - {g}", period="16-50",
                                    value=a.mean() - b.mean(), lo=lo, hi=hi, n=len(a) + len(b)))
    return out


def cluster_ols(y, X, cl):
    """OLS coefficients and cluster-robust standard errors."""
    A = np.linalg.pinv(X.T @ X)
    b = A @ X.T @ y
    u = X * (y - X @ b)[:, None]
    _, c = np.unique(cl, return_inverse=True)
    S = np.zeros((c.max() + 1, X.shape[1]))
    np.add.at(S, c, u)
    k = len(S)
    return b, np.sqrt(np.diag(A @ (S.T @ S) @ A) * k / (k - 1))


def c_types(m, d):
    out = []
    w = d[d.copies_before.isin([2, 3])]
    for cond, g0 in groups(w):
        for tokens, g in (("all", g0), ("word starts", g0[g0.word_start])):
            if g.empty:
                continue
            pid = pd.factorize(g.prompt_id)[0]
            n = pid.max() + 1
            for dev in ("1-q90", "1-p"):
                y = 1 - g["q90" if dev == "1-q90" else "p_tok"].to_numpy(float)
                Y, N = np.bincount(pid, y, n), np.bincount(pid, minlength=n).astype(float)
                for t in TYPES:
                    is_t = (g.token_type == t).to_numpy()
                    yt, nt = np.bincount(pid, y * is_t, n), np.bincount(pid, is_t, n).astype(float)
                    k = (nt > 0) & (nt < N)
                    if k.sum() < MIN_PROMPTS:
                        continue
                    f = lambda i: (yt[i].sum() / Y[i].sum()) / (nt[i].sum() / N[i].sum())
                    lo, hi = ci(f, n)
                    df = yt[k] / nt[k] - (Y - yt)[k] / (N - nt)[k]
                    X = np.column_stack([np.ones(len(g)), is_t, g.n_prev, np.log(g.cycle_len)]).astype(float)
                    b, se = cluster_ols(y, X, pid)
                    out.append(dict(model=m, cond=cond, tokens=tokens, dev=dev, type=t, share_pos=nt.sum() / N.sum(),
                                    mean_dev=yt.sum() / nt.sum(), ratio=f(np.arange(n)), lo=lo, hi=hi, paired=df.mean(),
                                    p=wilcoxon(df).pvalue if np.abs(df).sum() > 0 else 1.0, coef=b[1], coef_lo=b[1] - 1.96 * se[1],
                                    coef_hi=b[1] + 1.96 * se[1], n_prompts=int(k.sum())))
    return out


def e_penalty(m, d):
    out = []
    for cond, g in groups(d[d.copies_before >= 0]):
        x = g.assign(copies=g.copies_before.clip(upper=5))
        pp = x.groupby(["copies", "prompt_id"]).agg(rp=("rp_top", "mean"), top=("is_top", "mean"), allrp=("rp_top", "min"))
        for c, v in pp.groupby("copies"):
            out.append(dict(model=m, cond=cond, copies=int(c), stays_top_penalty=v.rp.mean(), top_plain=v.top.mean(),
                            whole_copy_kept=v.allrp.mean(), n=len(v)))
    return out


def checks(m, d) -> list[str]:
    x = d[((d.cond == "raw64") & ~d.forced) | ((d.cond == "icl") & d.copied & d.pos.between(0, 255))]
    bad = x[~x.is_top]
    s = [f"{m}: scored token not the argmax: {len(bad)} of {len(x)}; largest logit gap {bad.gap.max() if len(bad) else 0:.4f}"]
    rev = {"olmo1b-0724": "step1454000-tokens3048B"}.get(m, SRC[m][1])
    f = T / "entropy" / "forced" / f"{m}@{rev}.parquet"
    if f.exists():
        e = pd.read_parquet(f)
        for c in ("raw64", "icl"):
            a = d[(d.cond == c) & (d.offset == 0) & d.copies_before.between(0 if c == "raw64" else 1, 4)].pivot(
                index="prompt_id", columns="copies_before", values="entropy")
            b = e[e.cond == c].set_index("prompt_id")
            i = a.index.intersection(b.index)
            v = np.concatenate([(a.loc[i, k] - b.loc[i, f"b{k}"]).abs().to_numpy() for k in a])
            s.append(f"   entropy vs Fig 5, {c}: {len(i)} prompts (here {len(a)}, there {len(b)}), max difference {np.nanmax(v):.4f}")
    else:
        s.append("   entropy vs Fig 5: no stored file yet")
    k = json.loads((OUT / f"{m}_checks.json").read_text())
    return s + [f"   sampled tokens outside their nucleus, {a}: {v['outside']} of {v['tokens']} {v['examples'][:3]}" for a, v in k.items()]


def one(m):
    d = pd.read_parquet(OUT / f"{m}.parquet")
    return checks(m, d), b1(m, d), b2(m, d), b3(m, d), c_types(m, d), e_penalty(m, d)


def rules(B2, B3, C) -> list[str]:
    s = []
    x = B3[(B3.q == "q90") & (B3.copies == 4) & (B3.ahead == "64 tokens") & (B3.period == "16-50")].set_index(["cond", "model"])
    v = x.loc["Natural"].value.reindex(RULE_MODELS)
    s.append("B3 rule 1: " + ("running Natural loops mostly hold in all three" if (v >= .5).all() else
                              "sampling also breaks running loops in all three" if (v < .5).all() else "differs by model") + f" {v.round(3).to_dict()}")
    y = x.loc["Natural - ICL copied"].reindex(RULE_MODELS)
    s.append("B3 rule 2: " + ("Natural holds better" if (y.lo > 0).all() else "ICL holds better" if (y.hi < 0).all() else
                              "no difference in the same direction in all three"))
    z = B2[(B2.predictor == "mean entropy, first copy") & (B2.among == "first token right")].set_index("model").reindex(RULE_MODELS)
    s.append(f"B2: entropy predicts survival: {bool((z.lo > .5).all())}")
    for (cond, t), g in C[(C.tokens == "all") & C.model.isin(RULE_MODELS)].groupby(["cond", "type"]):
        ok = [sg for sg in (1, -1) if len(g) == 6 and ((np.where(sg > 0, g.lo, g.hi) - 1) * sg > 0).all() and (g.paired * sg > 0).all()
              and (g.q < .05).all() and (np.where(sg > 0, g.coef_lo, g.coef_hi) * sg > 0).all()]
        s.append(f"C {cond:10s} {t:9s}: " + ("MORE deviation" if 1 in ok else "LESS deviation" if -1 in ok else
                                             "no claim" if len(g) == 6 else "not tested in all three"))
    return s


def main():
    from repetition.stats import bh
    ms = [m for m in SRC if (OUT / f"{m}.parquet").exists()]
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(one, ms))
    B1, B2, B3, C, E = (pd.DataFrame([r for x in R for r in x[k]]) for k in range(1, 6))
    C["q"] = np.nan
    k = (C.tokens == "all") & C.model.isin(RULE_MODELS) & (C.cond != "ICL all")
    C.loc[k, "q"] = bh(C.loc[k, "p"].to_numpy())[1]
    C.loc[~k, "q"] = bh(C.loc[~k, "p"].to_numpy())[1]
    for n, x in zip(("b1", "b2", "b3", "c", "e"), (B1, B2, B3, C, E)):
        x.to_parquet(OUT / f"stats_{n}.parquet", compression="zstd", index=False)
    print("\n".join(s for x in R for s in x[0]))
    if set(RULE_MODELS) <= set(ms):
        print("\n".join(rules(B2, B3, C)))


if __name__ == "__main__":
    main()
