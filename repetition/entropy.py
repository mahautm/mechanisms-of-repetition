"""Entropy around repetition cycles, from the per-token entropies stored with every generation. CPU only.

  python -m repetition.entropy build EXP MODEL [MODEL ...]     -> tables/entropy/{EXP}_{MODEL}.parquet
  python -m repetition.entropy forced MODEL REV [REV ...]      -> tables/entropy/forced/{MODEL}@{REV}.parquet   (GPU)
  python -m repetition.entropy stats                           -> tables/entropy/cycle_stats.parquet, training_stats.parquet


Definitions. entropy[t] is the entropy (nats) of the distribution that predicts generated token t.
  Natural (raw32 / raw64), loop of period p starting at token o:
      b{n} = entropy[o + n p]                       prediction of the first token after n complete copies
      m{n} = mean entropy[o + (n-1) p : o + n p]    mean over the n-th copy
  ICL (icl), P = the block the prompt repeats twice (length p). Copies 1 and 2 are in the prompt:
      b1 = in-prompt prediction of the first token of copy 2, b2 = entropy[0], b3 = entropy[p], b4 = entropy[2p]
      m1 = mean over copy 1 (from its 2nd token), m2 = mean over copy 2, m3 = entropy[0:p] ...
      b0 does not exist: nothing precedes copy 1.
  For ICL generations that do not copy, positions from b3 on are not "after n copies"; use them only with repeats == 1.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from repetition.collect import _prompts, loop_is_prompt
from repetition.core.detect import describe_loop, paper_repeats
from repetition.core.io import read_jsonl_gz
from repetition.run_sweep import DATA

N = 4
OUT = DATA / "tables" / "entropy"
B, M = [f"b{n}" for n in range(N + 1)], [f"m{n}" for n in range(1, N + 1)]


def cycle_entropy(ent, onset: int, period: int, n: int = N) -> dict:
    """b0..bn and m1..mn for a loop starting at `onset`; NaN where the generation is too short."""
    e = np.asarray(ent, float)
    out = {f"b{i}": e[onset + i * period] if onset + i * period < len(e) else np.nan for i in range(n + 1)}
    for i in range(1, n + 1):
        a, z = onset + (i - 1) * period, onset + i * period
        out[f"m{i}"] = e[a:z].mean() if z <= len(e) else np.nan
    return out


def icl_entropy(prompt_ent, gen_ent, period: int, n: int = N) -> dict:
    """Same quantities for a prompt P P; prompt_ent[i] predicts prompt token i + 1, so token t has index t - 1."""
    full = np.concatenate([[np.nan], np.asarray(prompt_ent, float), np.asarray(gen_ent, float)])
    out = {"b0": np.nan}
    for i in range(1, n + 1):
        out[f"b{i}"] = full[i * period] if i * period < len(full) else np.nan
        seg = full[(i - 1) * period: i * period]
        out[f"m{i}"] = np.nanmean(seg) if len(seg) == period and np.isfinite(seg).any() else np.nan
    return out


def _row(r: dict, P) -> dict:
    gen, ent = r["gen"], r["entropy"]
    per, on, copies, cyc = describe_loop(gen)
    any_loop = bool(paper_repeats(gen))
    x = dict(prompt_id=r["prompt_id"], cond=r["cond"], repeats_any=any_loop, repeats=any_loop, period=per, onset=on,
             n_copies=copies, gen_len=len(gen), mean_all=float(np.mean(ent)) if ent else np.nan,
             prompt_entropy_last=(r.get("prompt_entropy") or [np.nan])[-1])
    x["mean_pre"] = float(np.mean(ent[:on])) if per and on > 0 else np.nan
    x["mean_loop"] = float(np.mean(ent[on:])) if per else np.nan
    # repeated part only: from the second copy on (an ICL copy of the prompt repeats from its first token)
    x["mean_rep"] = float(np.mean(ent[on + per:])) if per and on + per < len(ent) else np.nan
    if r["cond"] == "icl":
        x["repeats"] = any_loop and loop_is_prompt(cyc, P)
        if x["repeats"]:
            x["mean_rep"] = x["mean_loop"]
        x.update(icl_entropy(r["prompt_entropy"], ent, len(P)))
    elif per:
        x.update(cycle_entropy(ent, on, per))
    return x


def build(exp: str, model: str) -> pd.DataFrame:
    from repetition.core.arch import load_spec
    spec, out = load_spec(model), []
    for f in sorted((DATA / "results" / "behavior" / exp / model).glob("*/float32-L256-*/greedy/rows.jsonl.gz")):
        if not (f.parent / "_DONE.json").exists():
            continue
        name = f.parents[2].name
        parts = f.parents[1].name.split("-")                       # float32-L256-N2000-B128-mp...
        n, pool = int(parts[2][1:]), next(p for p in parts if p.startswith("mp"))
        rows = [r for r in read_jsonl_gz(f) if r["cond"] in ("raw32", "raw64", "icl")]
        P = _prompts(model, pool, n)
        for r in rows:
            if r["cond"] == "icl":
                assert r["prompt_len"] == 2 * len(P[int(r["prompt_id"])]), (name, r["prompt_id"])
        d = pd.DataFrame([_row(r, P.get(int(r["prompt_id"]))) for r in rows])
        d.insert(0, "revision", name)
        d.insert(1, "step", spec.revision(name).step)
        out.append(d)
        print(f"{model} {name}: {len(d)} rows", flush=True)
    df = pd.concat(out, ignore_index=True)
    df.insert(0, "model", model)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / f"{exp}_{model}.parquet", compression="zstd", index=False)
    return df


def forced(model_key: str, revisions: list[str], exp: str = "main", n: int = 1000, batch_size: int = 16) -> None:
    """The same quantities on forced text, so that no prompt is lost to selection:
      icl    P repeated N times for EVERY prompt (the free-running version keeps only the prompts that copy);
      raw64  prompt + text up to the loop + N copies of the loop, for EVERY looping prompt, however long the loop.
    The sequences end one token after the N-th copy, whose prediction gives b{N}."""
    from repetition.core.arch import load_spec
    from repetition.core.generate import score_prompts
    from repetition.core.load import load
    from repetition.core.prompts import condition_ids
    from repetition.collect import _tok_pool
    spec = load_spec(model_key)
    (OUT / "forced").mkdir(parents=True, exist_ok=True)
    for rev in revisions:
        dst = OUT / "forced" / f"{model_key}@{rev}.parquet"
        if dst.exists():
            print(f"task {rev} skip", flush=True)
            continue
        f = next((DATA / "results" / "behavior" / exp / model_key / rev).glob("float32-L256-*/greedy/rows.jsonl.gz"))
        parts = f.parents[1].name.split("-")
        N0, pool = int(parts[2][1:]), next(p for p in parts if p.startswith("mp"))
        tok, pl = _tok_pool(model_key, pool, N0)
        P = _prompts(model_key, pool, N0)
        raw = dict(zip(map(int, pl.prompt_id), condition_ids(tok, pl, "raw64")))
        keep = {int(p) for p in pl.prompt_id[:n]}
        meta, seqs = [], []
        for pid in sorted(keep):
            meta.append(dict(prompt_id=pid, cond="icl", start=0, period=len(P[pid])))
            seqs.append((P[pid] * (N + 1))[: N * len(P[pid]) + 1])
        for r in read_jsonl_gz(f):
            if r["cond"] == "raw64" and int(r["prompt_id"]) in keep and paper_repeats(r["gen"]):
                per, on, _, cyc = describe_loop(r["gen"])
                ids = raw[int(r["prompt_id"])] + r["gen"][:on]
                meta.append(dict(prompt_id=int(r["prompt_id"]), cond="raw64", start=len(ids), period=per))
                seqs.append(ids + (list(cyc) * (N + 1))[: N * per + 1])
        out = load(spec, rev, "float32")
        lm, t2 = (out[0], out[1]) if isinstance(out, tuple) else (out, tok)
        rows = []
        for i, x in score_prompts(lm, t2, seqs, batch_size):
            m = meta[i]
            full = np.concatenate([[np.nan], x["prompt_entropy"]])
            q = icl_entropy(full[1:], [], m["period"]) if m["cond"] == "icl" else cycle_entropy(full, m["start"], m["period"])
            rows.append({"model": model_key, "revision": rev, "step": spec.revision(rev).step, **m, **q})
        pd.DataFrame(rows).to_parquet(dst, compression="zstd", index=False)
        del lm, out
        import gc, torch
        gc.collect(); torch.cuda.empty_cache()
        print(f"task {rev} done {len(rows)} sequences", flush=True)


def boot_ci(x, fn=np.mean, n: int = 2000, seed: int = 0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    v = fn(x[rng.integers(0, len(x), (n, len(x)))], axis=1)
    return tuple(np.percentile(v, [2.5, 97.5]))


def _fixed(d: pd.DataFrame) -> pd.DataFrame:
    """Repeating generations long enough to give every boundary up to N copies: the same prompts at every n."""
    need = [f"b{i}" for i in range(1, N + 1)]
    return d[d.repeats.astype(bool) & d[need].notna().all(axis=1)]


def _stats_file(f) -> tuple:
    from scipy.stats import levene, mannwhitneyu
    cyc, tr, var = [], [], []
    for f in [f]:
        df = pd.read_parquet(f)
        for (m, rev, step), g in df.groupby(["model", "revision", "step"]):
            sel = {c: _fixed(g[g.cond == c]) for c in ("raw32", "raw64", "icl")}
            for c, d in sel.items():
                for q in B + M:
                    v = d[q].dropna()
                    if len(v) < 2:
                        continue
                    lo, hi = boot_ci(v)
                    ml, mh = boot_ci(v, np.median)
                    cyc.append(dict(model=m, revision=rev, step=step, cond=c, q=q, n=len(v), mean=v.mean(), lo=lo, hi=hi,
                                    median=v.median(), med_lo=ml, med_hi=mh, sd=v.std()))
            for q in B[1:] + M:
                a, b = sel["raw64"][q].dropna(), sel["icl"][q].dropna()
                if len(a) > 9 and len(b) > 9:
                    s = levene(a, b, center="median")               # Brown-Forsythe
                    var.append(dict(model=m, revision=rev, step=step, q=q, n_natural=len(a), n_icl=len(b),
                                    F=s.statistic, p_bf=s.pvalue, sd_natural=a.std(), sd_icl=b.std(),
                                    p_mwu=mannwhitneyu(a, b).pvalue))
            for c in ("raw32", "raw64", "icl"):
                d = g[g.cond == c]
                for name, x in (("repeats", d[d.repeats.astype(bool)]), ("no loop", d[~d.repeats_any.astype(bool)]),
                                ("other loop", d[d.repeats_any.astype(bool) & ~d.repeats.astype(bool)])):
                    for q in ("mean_all", "mean_pre", "mean_loop", "mean_rep", "prompt_entropy_last"):
                        v = x[q].dropna()
                        if len(v) > 1:
                            lo, hi = boot_ci(v)
                            tr.append(dict(model=m, revision=rev, step=step, cond=c, group=name, q=q, n=len(v),
                                           mean=v.mean(), lo=lo, hi=hi, sd=v.std(), median=v.median()))
    return cyc, tr, var


def stats() -> None:
    from multiprocessing import Pool
    with Pool(4) as pool:                                          # one process per model
        parts = pool.map(_stats_file, sorted(OUT.glob("main_*.parquet")))
    cyc, tr, var = (sum((x[i] for x in parts), []) for i in range(3))
    for name, r in (("cycle_stats", cyc), ("training_stats", tr), ("variance_tests", var)):
        pd.DataFrame(r).to_parquet(OUT / f"{name}.parquet", compression="zstd", index=False)
        print(name, len(r))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        for mod in sys.argv[3:]:
            build(sys.argv[2], mod)
    elif sys.argv[1] == "forced":
        forced(sys.argv[2], sys.argv[3:])
    else:
        stats()
