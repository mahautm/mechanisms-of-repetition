"""Behavioural runs: generate from every prompt, model, checkpoint and decoding setting of an experiment file.

  python -m repetition.run_sweep check  configs/exp/development.yaml [--live]   # every revision exists
  python -m repetition.run_sweep plan   configs/exp/development.yaml > tasks.jsonl
  python -m repetition.run_sweep stage  --tasks tasks.jsonl              # CPU job: download weights
  python -m repetition.run_sweep run    --tasks tasks.jsonl --shard i/K  # GPU job

A task is one (model, revision, dtype, length, N, batch, pool); it runs every decoding x condition and writes
one directory per decoding: rows.jsonl.gz (one row per prompt x condition) + _DONE.json. Finished directories
are skipped, so jobs can be resubmitted after preemption. Tasks are dealt to shards by estimated cost (LPT).
Revisions at step <= 512 and synthetic inits run in float32 unless a block names its dtypes.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

import yaml

from repetition.core.arch import CONFIG_DIR, load_spec

DATA = Path(os.environ.get("REPETITION_DATA", Path(__file__).resolve().parents[1] / "results"))
NEAR_INIT_STEP = 512
# relative cost: params (B) and measured generation speed per dtype (Pythia-1.4B: 874 / 1819 / 3786 tok/s)
SIZE = {"14m": 0.014, "31m": 0.031, "70m": 0.07, "160m": 0.16, "410m": 0.41, "1.4b": 1.4, "1b": 1.2, "7b": 7.0}
DT_COST = {"float32": 4.3, "float16": 2.1, "bfloat16": 1.0}


def _exp(path: str) -> dict:
    p = Path(path)
    if p.suffix not in (".yaml", ".yml"):
        p = CONFIG_DIR / "exp" / f"{path}.yaml"
    return yaml.safe_load(p.read_text())


def _revisions(spec, sel) -> list[str]:
    if isinstance(sel, list):
        return sel
    if ":" in sel:                       # grid:k -> first k revisions of a grid
        g, k = sel.split(":")
        return spec.grids[g][: int(k)]
    return spec.grids[sel]


def _dtype_for(spec, rev: str, block_dtype):
    if block_dtype:
        return block_dtype
    r = spec.revision(rev)
    if r.synthetic or (rev != "main" and r.step is not None and r.step <= NEAR_INIT_STEP):
        return "float32"
    return spec.dtype


def _cost(t: dict) -> float:
    size = next((v for k, v in SIZE.items() if f"-{k}" in t["model"]), 1.2)
    return (0.3 + size) * DT_COST[t["dtype"]] * len(t["decodings"]) * len(t["conditions"]) * \
        t["n"] * t["max_new_tokens"] / 1e6


def out_dir(t: dict, dec_tag: str) -> Path:
    pool = Path(t["pool"]).stem.replace("minipile_pool", "mp")
    return DATA / "results" / "behavior" / t["exp"] / t["model"] / t["revision"].replace(":", "_") / \
        f"{t['dtype']}-L{t['max_new_tokens']}-N{t['n']}-B{t['batch_size']}-{pool}" / dec_tag


def plan(exp: dict) -> list[dict]:
    from repetition.core.generate import Decoding
    tasks = []
    for block in exp["blocks"]:
        for mkey, sel in block["models"].items():
            spec = load_spec(mkey)
            for rev in _revisions(spec, sel):
                for dtype in block.get("dtypes", [None]):
                    tasks.append(dict(
                        exp=exp["name"], block=block["name"], model=mkey, revision=rev,
                        dtype=_dtype_for(spec, rev, dtype),
                        conditions=list(block.get("conditions", exp["conditions"])),
                        n=block.get("n", exp["n"]), max_new_tokens=block.get("max_new_tokens", exp["max_new_tokens"]),
                        decodings=list(block.get("decodings", [{}])),
                        batch_size=block.get("batch_size", exp.get("batch_size", 128)),
                        pool=block.get("pool", exp.get("pool", "prompts/minipile_pool.parquet"))))
    # one model load per (model, revision, dtype, length, n, batch, pool): conditions and decodings are unioned
    merged: dict[tuple, dict] = {}
    for t in tasks:
        k = (t["model"], t["revision"], t["dtype"], t["max_new_tokens"], t["n"], t["batch_size"], t["pool"])
        if k not in merged:
            merged[k] = t
            continue
        m = merged[k]
        m["conditions"] += [c for c in t["conditions"] if c not in m["conditions"]]
        m["decodings"] += t["decodings"]
        m["block"] += "+" + t["block"]
    out = list(merged.values())
    for t in out:                        # decodings deduplicated by tag ({} == {do_sample: false})
        seen, decs = set(), []
        for d in t["decodings"]:
            tag = Decoding(**d).tag
            if tag not in seen:
                seen.add(tag)
                decs.append(d)
        t["decodings"] = decs
    out.sort(key=lambda t: (-_cost(t), t["model"], t["revision"], t["dtype"]))
    for i, t in enumerate(out):
        t["task_id"] = i
        t["cost"] = round(_cost(t), 3)
    dirs = [out_dir(t, Decoding(**d).tag) for t in out for d in t["decodings"]]
    assert len(dirs) == len(set(dirs)), "two (task, decoding) pairs would write the same directory"
    return out


def shard_of(tasks: list[dict], k: int) -> dict[int, int]:
    """Longest-processing-time assignment task_id -> shard; deterministic given the task list."""
    load = [0.0] * k
    owner = {}
    for t in sorted(tasks, key=lambda t: (-t["cost"], t["task_id"])):
        s = min(range(k), key=lambda i: (load[i], i))
        owner[t["task_id"]] = s
        load[s] += t["cost"]
    return owner


def check(exp: dict, live: bool = False) -> int:
    bad = 0
    for mkey in sorted({m for b in exp["blocks"] for m in b["models"]}):
        spec = load_spec(mkey)
        names = {}
        for repo in {r.repo for r in spec.revisions if not r.synthetic}:
            names[repo] = _refs(repo, live)
        for r in spec.revisions:
            if r.synthetic:
                continue
            ok = r.hf_rev in names[r.repo]
            bad += not ok
            if not ok:
                print(f"MISSING {mkey}: {r.repo}@{r.hf_rev}")
        print(f"{mkey}: {len(spec.revisions)} revisions checked")
    return bad


def _refs(repo: str, live: bool) -> set:
    cache = CONFIG_DIR / "refs" / (repo.replace("/", "_") + ".json.gz")
    if not live and cache.exists():
        d = json.load(gzip.open(cache))
        return {b["name"] for b in d["branches"]} | {t["name"] for t in d.get("tags", [])}
    from huggingface_hub import list_repo_refs
    refs = list_repo_refs(repo)
    return {b.name for b in refs.branches} | {t.name for t in refs.tags}


def stage(tasks: list[dict]):
    from repetition.core.load import stage as stage_one
    todo = list(dict.fromkeys((t["model"], t["revision"]) for t in tasks))
    for i, (m, r) in enumerate(todo):
        t0 = time.time()
        p = stage_one(load_spec(m), r)
        print(f"staged {i + 1}/{len(todo)} {m}@{r} {time.time() - t0:.0f}s {p}", flush=True)


def run(tasks: list[dict], shard: str):
    import traceback

    import torch
    from repetition.core.detect import detect, detect_single
    from repetition.core.generate import Decoding, generate, score_prompts
    from repetition.core.io import is_done, mark_done, write_jsonl_gz
    from repetition.core.load import load
    from repetition.core.prompts import condition_ids, load_pool

    i, k = map(int, shard.split("/"))
    owner = shard_of(tasks, k)
    mine = sorted([t for t in tasks if owner[t["task_id"]] == i], key=lambda t: t["task_id"])
    print(f"shard {i}/{k}: {len(mine)} tasks, cost {sum(t['cost'] for t in mine):.1f}", flush=True)
    failed = []
    for n_done, t in enumerate(mine):
        decs = [Decoding(**d) for d in t["decodings"]]
        todo = [d for d in decs if not is_done(out_dir(t, d.tag))]
        if not todo:
            print(f"task {n_done + 1}/{len(mine)} skip (done) {t['model']}@{t['revision']}", flush=True)
            continue
        t0, model = time.time(), None
        try:
            spec = load_spec(t["model"])
            model, tok, meta = load(spec, t["revision"], t["dtype"])
            pool = load_pool(DATA / t["pool"], t["n"])
            prompts = {c: condition_ids(tok, pool, c, spec.add_bos) for c in t["conditions"]}
            scored = {c: dict(score_prompts(model, tok, prompts[c], t["batch_size"])) for c in t["conditions"]}
            for dec in todo:
                rows, t1, ntok = [], time.time(), 0
                for cond in t["conditions"]:
                    for j, g in generate(model, tok, prompts[cond], t["max_new_tokens"], dec, t["batch_size"]):
                        lp = detect(g["gen"])
                        ntok += len(g["gen"])
                        rows.append(dict(prompt_id=int(pool.prompt_id[j]), pool_rank=int(pool.pool_rank[j]),
                                         cond=cond, prompt_len=len(prompts[cond][j]), **lp.row(), cycle=lp.cycle,
                                         **detect_single(g["gen"]), **g, **scored[cond][j]))
                od = out_dir(t, dec.tag)
                n = write_jsonl_gz(od / "rows.jsonl.gz", rows)
                mark_done(od, rows=n, seconds=round(time.time() - t1, 1), gen_tokens=ntok,
                          tok_per_s=round(ntok / max(time.time() - t1, 1e-6)), decoding=dec.__dict__,
                          gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                          task=t, **meta)
                rate = {c: round(sum(r["repeats"] for r in rows if r["cond"] == c) /
                                 max(1, sum(r["cond"] == c for r in rows)), 3) for c in t["conditions"]}
                print(f"  {t['model']}@{t['revision']} {t['dtype']} {dec.tag}: {rate} "
                      f"({ntok / (time.time() - t1):.0f} tok/s)", flush=True)
            print(f"task {n_done + 1}/{len(mine)} done {t['model']}@{t['revision']} {time.time() - t0:.0f}s",
                  flush=True)
        except Exception:
            failed.append(f"{t['model']}@{t['revision']}")
            print(f"task {n_done + 1}/{len(mine)} FAILED {t['model']}@{t['revision']}", flush=True)
            traceback.print_exc()
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if failed:
        print(f"FAILED tasks: {failed}", flush=True)
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "plan", "stage", "run"])
    ap.add_argument("exp", nargs="?")
    ap.add_argument("--tasks")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(1 if check(_exp(a.exp), a.live) else 0)
    if a.cmd == "plan":
        for t in plan(_exp(a.exp)):
            print(json.dumps(t))
        return
    tasks = [json.loads(l) for l in open(a.tasks)]
    stage(tasks) if a.cmd == "stage" else run(tasks, a.shard)


if __name__ == "__main__":
    main()
