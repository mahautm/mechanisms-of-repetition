"""Small sets of heads removed (mean ablation): does the original loop survive, do suppressing heads hold looping back, and
what does it cost on ordinary text?

  python -m repetition.small_sets MODEL REV FAMILY      (GPU) -> tables/small_sets/{MODEL}@{FAMILY}.{gen,loss}.parquet

FAMILY  copying   heads that support copying most, top 2, 4, 8
        natural   heads that support Natural repetition most, top 2, 4, 8
        suppress  heads that hold Natural repetition back (delta >= 0.1, q < .05): top 4, 8 and all of them
Heads are ranked on one half of the prompts and removed on the 500 prompts of the other half. Control: 10 random sets with the
same number of heads in each layer. Tests:
  natural   free generation after 64-token Natural prompts
  copying   free generation after copying prompts
  matched   the context already holds two copies of the intact model's Natural loop (a copying prompt always does)
Outcome against the intact model's loop (for copying: the prompt): same, near (at most 10% of the tokens differ), new
(another loop), none, ended. The loss is measured on 200 documents of the MiniPile test split, first 512 tokens.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from repetition.perturb import classify
from repetition.run_sweep import DATA

OUT = DATA / "tables" / "small_sets"
# experiment block (configs/exp/heads.yaml, ablate_sets) whose ranking is used
BLOCK = {("pythia-1.4b", "natural"): "natural_mean", ("olmo2-0425-1b", "natural"): "natural_olmo2",
         ("pythia-1.4b", "copying"): "over_training", ("olmo2-0425-1b", "copying"): "over_training"}


def suppressors(model: str, rev: str, exp: str = "heads") -> tuple[pd.DataFrame, int]:
    """All heads by their mean effect on Natural repetition (largest first) on half A, and how many pass the test there."""
    import pyarrow.dataset as ds
    from scipy.stats import wilcoxon
    from repetition.head_effects import EFFECT, Q
    from repetition.stats import bh
    f = sorted((DATA / "results" / "ablation" / exp / model / rev / "float32-mean").glob("*/ablate.parquet"))
    d = ds.dataset(f).to_table(columns=["layer", "head", "prompt_id", "delta"], filter=(
        ds.field("level") == "readout") & (ds.field("condition") == "natural") & (ds.field("n_ablated") == 1) &
        (ds.field("split") == "A") & ds.field("k").isin([1, 2, 3])).to_pandas()
    p = d.groupby(["layer", "head", "prompt_id"]).delta.mean().reset_index()
    t = p.groupby(["layer", "head"]).delta.agg(score="mean", p=lambda v: wilcoxon(v).pvalue if (v != 0).any() else 1.0).reset_index()
    ok = (t.score >= EFFECT) & (bh(t.p.to_numpy())[1] < Q)
    return t.sort_values("score", ascending=False)[["layer", "head", "score"]].reset_index(drop=True), int(ok.sum())


def ranking(model: str, rev: str, family: str, exp: str, block: str | None) -> tuple[pd.DataFrame, list[int]]:
    if family == "suppress":
        s, n = suppressors(model, rev, exp)
        return s, sorted({k for k in (4, 8) if k < n} | {n})
    f = DATA / "results" / "ablation_sets" / exp / model / rev / "float32-mean" / f"topk-{block or BLOCK[model, family]}" / "_DONE.json"
    return pd.DataFrame(json.loads(f.read_text())["ranking"], columns=["layer", "head", "score"]), [2, 4, 8]


def matched_context(prompt, gen):
    """(prompt + output up to the end of the second copy, cycle); None if the output does not loop."""
    from repetition.core.detect import describe_loop, paper_repeats
    if not len(gen) or not paper_repeats(gen):
        return None
    per, on, _, cyc = describe_loop(gen)
    return (list(prompt) + list(gen[:on + 2 * per]), list(cyc)) if cyc else None


def run(a):
    import torch
    from repetition import ablate as A
    from repetition.core.arch import load_spec
    from repetition.core.load import load
    from repetition.core.prompts import condition_ids
    spec = load_spec(a.model)
    scores, ks = ranking(a.model, a.revision, a.family, a.exp, a.block)
    model, tok, _ = load(spec, a.revision, "float32")
    L, H, _ = A._dims(model, spec)
    sets = A.topk_sets(scores, ks, 0, 0, [(l, h) for l in range(L) for h in range(H)], n_random_lm=a.draws)
    z = np.load(DATA / "results" / "ablation_sets" / a.exp / a.model / a.revision / "float32-mean_z" / "mean_z.npz", allow_pickle=False)
    mean_z = torch.from_numpy(z["mean_z"])
    task = dict(params=dict(n_prompts=a.prompts, gen=dict(n=a.prompts // 2), ppl=dict(sources=["test512"], n_test=a.docs)),
                pool="prompts/minipile_pool.parquet", behavior=dict(n=a.prompts))
    pool, _ = A.gen_pool(task)
    pids = [int(p) for p in pool.prompt_id]
    raw = [list(x) for x in condition_ids(tok, pool, "raw64", spec.add_bos)]
    icl = [list(x) for x in condition_ids(tok, pool, "icl", spec.add_bos)]
    P = [x[len(x) % 2:][:len(x) // 2] for x in icl]                    # start token (if any) + P + P
    assert all(x[-2 * len(p):] == p + p for x, p in zip(icl, P))
    todo = [A.Mask("none", (), dict(rep=0, k_set=0, heads="[]"))] + sets
    frames, items, t0 = [], [], time.time()
    for n, s in enumerate(todo):
        def gen(prompts):
            return A.generate_ablated(model, spec, tok, prompts, list(s.heads), mode="mean", mean_z=mean_z,
                                      max_new_tokens=a.new_tokens, batch_size=128) if prompts else []
        rn, rc = gen(raw), gen(icl)
        if n == 0:                                                     # the intact model defines the original loops
            m = [matched_context(p, r["gen"]) for p, r in zip(raw, rn)]
            items = [(i, *x) for i, x in enumerate(m) if x]
            loop = {i: c for i, _, c in items}
        rm, rows = gen([c for _, c, _ in items]), []
        for test, idx, res in (("natural", range(len(raw)), rn), ("copying", range(len(icl)), rc), ("matched", [i for i, _, _ in items], rm)):
            for i, r in zip(idx, res):
                orig = P[i] if test == "copying" else loop.get(i)
                o = classify(r["gen"], orig, r["eos_pos"])["outcome"] if orig else None
                rows.append(dict(test=test, prompt_id=pids[i], loops=bool(r["repeats"]), outcome=o, gen_ids=[int(t) for t in r["gen"]]))
        frames.append(pd.DataFrame(rows).assign(set=s.label, **{k: s.meta[k] for k in ("rep", "k_set", "heads")}))
        print(f"set {n + 1}/{len(todo)} {s.label}[{s.meta['rep']}] ({time.time() - t0:.0f}s)", flush=True)
    src, _ = A.heldout_seqs(task, spec, tok)
    loss = A.heldout_nll(model, spec, tok, src, todo, mode="mean", mean_z=mean_z)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, d in (("loss", loss), ("gen", pd.concat(frames, ignore_index=True))):
        f = OUT / f"{a.model}@{a.family}.{name}.parquet"
        d.assign(model=a.model, revision=a.revision, family=a.family).to_parquet(f, compression="zstd", index=False)
        print(f"wrote {f}")


if __name__ == "__main__":
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("revision")
    ap.add_argument("family", choices=["copying", "natural", "suppress"])
    ap.add_argument("--exp", default="heads", help="experiment with the single-head and head-set results")
    ap.add_argument("--block", help="block of that experiment whose ranking is used")
    ap.add_argument("--prompts", type=int, default=1000)
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--docs", type=int, default=200)
    ap.add_argument("--new-tokens", type=int, default=256)
    with torch.no_grad():
        run(ap.parse_args())
