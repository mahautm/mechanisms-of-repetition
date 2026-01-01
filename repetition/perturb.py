"""Single-token test: change ONE token inside a loop, go back to greedy, see where the model ends up.

  python -m repetition.perturb run MODEL REV [REV ...] [--n 1000] [--limit K]   (GPU) -> tables/perturb/{MODEL}@{REV}.parquet
  python -m repetition.perturb stats                                          -> tables/perturb_stats.parquet, printed

Loops come from the stored greedy generations of the main
sweep. Context = prompt + text up to the loop + c complete copies + `offset` tokens of the next copy. ICL: the loop is the
prompt block P, and its two copies in the prompt count, so c = 2 is a change in the first copy the model writes.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from repetition.collect import _prompts, _tok_pool, loop_is_prompt
from repetition.core.detect import describe_loop, paper_repeats
from repetition.core.io import read_jsonl_gz
from repetition.run_sweep import DATA

OUT = DATA / "tables" / "perturb"
COPIES, DRAWS, NEW, MAX_CTX, NEAR = (2, 4, 8), 3, 512, 1500, 0.10


def mismatch(cycle, orig) -> float:
    """Smallest share of differing tokens between `cycle` and any rotation of `orig` tiled to its length; 1.0 when the
    period of `cycle` is not a multiple of that of `orig`."""
    c, o = np.asarray(cycle), np.asarray(orig)
    if len(c) == 0 or len(c) % len(o):
        return 1.0
    t = np.tile(o, len(c) // len(o))
    return float(min((c != np.roll(t, -i)).mean() for i in range(len(o))))


def classify(gen, orig, eos_pos: int = -1) -> dict:
    """Outcome of the greedy text written after the changed token."""
    per, on, copies, cyc = describe_loop(gen) if len(gen) else (0, -1, 0.0, None)
    if len(gen) and paper_repeats(gen) and cyc:
        m = 0.0 if loop_is_prompt(cyc, orig) else mismatch(cyc, orig)
        out = "same" if m == 0 else "near" if m <= NEAR else "new"
    else:
        m, out = 1.0, "ended" if eos_pos >= 0 else "none"
    return dict(outcome=out, mismatch=m, new_period=per, new_onset=on, gen_len=len(gen))


def contexts(model: str, rev: str, n: int, seed: int = 0) -> list[dict]:
    from repetition.core.prompts import condition_ids
    f = next((DATA / "results" / "behavior" / "main" / model / rev).glob("float32-L256-*/greedy/rows.jsonl.gz"))
    parts = f.parents[1].name.split("-")
    pool = next(p for p in parts if p.startswith("mp"))
    tok, pl = _tok_pool(model, pool, int(parts[2][1:]))
    P = _prompts(model, pool, int(parts[2][1:]))
    raw = dict(zip(map(int, pl.prompt_id), condition_ids(tok, pl, "raw64")))
    keep = {int(p) for p in pl.prompt_id[:n]}
    out = []
    for r in read_jsonl_gz(f):
        pid = int(r["prompt_id"])
        if pid not in keep or r["cond"] not in ("raw64", "icl") or not paper_repeats(r["gen"]):
            continue
        per, on, _, cyc = describe_loop(r["gen"])
        if r["cond"] == "icl":
            if not loop_is_prompt(cyc, P[pid]):
                continue
            head, cyc = [], list(P[pid])
        else:
            head, cyc = list(raw[pid]) + list(r["gen"][:on]), list(cyc)
        for c in COPIES:
            off = int(np.random.default_rng([seed, pid, c, r["cond"] == "icl"]).integers(len(cyc)))
            ctx = head + cyc * c + cyc[:off]
            out.append(dict(prompt_id=pid, cond=r["cond"], copies=c, offset=off, period=len(cyc), cycle=cyc, ctx=ctx,
                            expected=cyc[off], fits=len(ctx) <= MAX_CTX))
    return out


def run(model_key: str, revisions, n: int = 1000, limit: int = 0, budget: int = 60000):
    import torch
    from repetition.core.arch import load_spec
    from repetition.core.generate import Decoding, batches_by_length, generate
    from repetition.core.load import load
    spec = load_spec(model_key)
    OUT.mkdir(parents=True, exist_ok=True)
    for rev in revisions:
        dst = OUT / f"{model_key}@{rev}.parquet"
        if dst.exists() and not limit:
            print(f"task {rev} skip", flush=True)
            continue
        items = contexts(model_key, rev, n)
        skipped = sum(not x["fits"] for x in items)
        items = [x for x in items if x["fits"]]
        if limit:
            items = items[:limit] + items[-limit:]
        model, tok, _ = load(spec, rev, "float32")
        dev, pad = next(model.parameters()).device, tok.pad_token_id
        with torch.no_grad():
            for idx in batches_by_length([len(x["ctx"]) for x in items], 32, 0):
                w = max(len(items[i]["ctx"]) for i in idx)
                ids = torch.tensor([[pad] * (w - len(items[i]["ctx"])) + items[i]["ctx"] for i in idx], device=dev)
                mask = torch.tensor([[0] * (w - len(items[i]["ctx"])) + [1] * len(items[i]["ctx"]) for i in idx], device=dev)
                pos = (mask.cumsum(-1) - 1).clamp(min=0)
                p = torch.softmax(model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
                                  .logits[:, -1].double(), -1).cpu()
                for j, i in enumerate(idx):
                    x = items[i]
                    x.update(p_expected=float(p[j, x["expected"]]), greedy=int(p[j].argmax()))
                    q = p[j].clone()
                    q[x["expected"]] = 0
                    g = torch.Generator().manual_seed(x["prompt_id"] * 10 + x["copies"])
                    x["alts"] = torch.multinomial(q, DRAWS, replacement=True, generator=g).tolist()
                    x["p_alts"] = [float(p[j, a]) for a in x["alts"]]
        rows, prompts = [], []
        for x in items:
            base = {k: x[k] for k in ("prompt_id", "cond", "copies", "offset", "period", "p_expected", "greedy", "expected")}
            for d, (a, pa) in enumerate([(x["expected"], x["p_expected"])] + list(zip(x["alts"], x["p_alts"]))):
                rows.append(dict(base, arm="control" if d == 0 else "changed", draw=d, token=a, p_token=pa, cycle=x["cycle"]))
                prompts.append(x["ctx"] + [a])
        eos = tok.eos_token_id
        live = [i for i, r in enumerate(rows) if r["token"] != eos]
        for i in set(range(len(rows))) - set(live):
            rows[i].update(classify([], rows[i]["cycle"], 0), gen=[], eos_pos=0)
        print(f"{model_key}@{rev}: {len(items)} contexts ({skipped} too long), {len(live)} generations", flush=True)
        done = 0
        for k, g in generate(model, tok, [prompts[i] for i in live], NEW, Decoding(), 256, budget):
            r = rows[live[k]]
            r.update(classify(g["gen"], r["cycle"], g["eos_pos"]), gen=g["gen"], eos_pos=g["eos_pos"])
            done += 1
            if done % 256 == 0:
                print(f"{done}/{len(live)}", flush=True)
        df = pd.DataFrame(rows).assign(model=model_key, revision=rev, step=spec.revision(rev).step)
        df.to_parquet(dst.with_suffix(".partial.parquet") if limit else dst, compression="zstd", index=False)
        print(df.groupby(["cond", "copies", "arm"]).outcome.value_counts(normalize=True).unstack(fill_value=0).round(3)
              .to_string(), flush=True)
        print(f"task {rev} done", flush=True)
        del model
        torch.cuda.empty_cache()


CLASSES = ["same", "near", "new", "none", "ended"]


def stats():
    d = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("*.parquet")) if ".partial" not in f.name])
    d["leaves"] = ~d.outcome.isin(["same", "near"])
    out = []
    for key, x in d.groupby(["model", "step", "cond", "copies", "arm"]):
        pp = x.groupby("prompt_id")                    # prompt = unit; the 3 draws are averaged first
        leave, dev = pp.leaves.mean(), 1 - pp.p_expected.first()
        rng = np.random.default_rng(0)
        b = leave.to_numpy()[rng.integers(len(leave), size=(2000, len(leave)))].mean(1)
        out.append(dict(zip(["model", "step", "cond", "copies", "arm"], key), n=len(leave),
                        **{c: pp.outcome.apply(lambda o, c=c: (o == c).mean()).mean() for c in CLASSES},
                        leaves=leave.mean(), leaves_lo=np.quantile(b, .025), leaves_hi=np.quantile(b, .975),
                        p_change=dev.mean(), p_change_median=dev.median(), p_leave_per_sample=(dev * leave).mean(),
                        greedy_is_expected=(x.greedy == x.expected).mean()))
    s = pd.DataFrame(out)
    s.to_parquet(DATA / "tables" / "perturb_stats.parquet", compression="zstd", index=False)
    print(s.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "stats"])
    ap.add_argument("model", nargs="?")
    ap.add_argument("revs", nargs="*")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    run(a.model, a.revs, a.n, a.limit) if a.cmd == "run" else stats()
