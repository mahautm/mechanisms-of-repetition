"""Per-head analyses: ablation of single heads and of head sets, direct logit attribution, attention, head types.

  python -m repetition.run_analysis check  EXP [--only A,B] [--allow-missing]  # checkpoints and behaviour runs exist
  python -m repetition.run_analysis plan   EXP [--only A,B] > tasks.jsonl
  python -m repetition.run_analysis stage  --tasks tasks.jsonl                 # download weights (CPU)
  python -m repetition.run_analysis run    --tasks tasks.jsonl --shard i/K     # GPU

An experiment file names its analyses as {name: overrides}; overrides replace top-level keys for that analysis. Each analysis
is a function tasks(exp) -> [task]; a task has kind, cost and out, the directory that holds _DONE.json when finished.
Finished tasks are skipped; a failed task does not stop the others (exit code 1).
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time

from repetition.run_sweep import _exp, shard_of

# analysis name -> (module, tasks function)
ANALYSES = {
    "ablate": ("repetition.ablate", "tasks"),
    "ablate_sets": ("repetition.ablate", "tasks"), 
    "dla": ("repetition.attribution.dla_sweep", "tasks"),
    "attn_focus": ("repetition.attention", "focus_tasks"),
    "head_types": ("repetition.attention", "head_tasks"),
}
# task kind -> module with run(task)
KINDS = {
    "ablate": "repetition.ablate", "topk": "repetition.ablate",
    "dla": "repetition.attribution.dla_sweep",
    "attn_focus": "repetition.attention", "head_types": "repetition.attention",
}
# analysis -> analyses whose outputs it reads (run those first)
DEPENDS = {"ablate_sets": {"ablate"}}


def dependency_conflicts(names) -> list[tuple[str, str]]:
    names = set(names)
    return sorted((a, b) for a, deps in DEPENDS.items() if a in names for b in deps if b in names)


def _module(name: str):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name == name:
            raise ModuleNotFoundError(f"{name} does not exist") from e
        raise


def analyses(exp: dict, only=None) -> dict:
    """{analysis name: sub-exp} with per-analysis overrides applied."""
    a = exp.get("analyses")
    assert a, f"exp {exp.get('name')}: no `analyses` key"
    a = {n: {} for n in a} if isinstance(a, list) else {n: (v or {}) for n, v in a.items()}
    if only:
        missing = set(only) - set(a)
        assert not missing, f"--only {sorted(missing)} not in the exp's analyses {sorted(a)}"
        a = {n: v for n, v in a.items() if n in only}
    out = {}
    for n, over in a.items():
        assert n in ANALYSES, f"unknown analysis {n!r}; registry: {sorted(ANALYSES)}"
        sub = {k: v for k, v in exp.items() if k != "analyses"}
        sub.update(over)
        out[n] = sub
    return out


def plan(exp: dict, only=None) -> list[dict]:
    tasks = []
    for a, b in dependency_conflicts(analyses(exp, only)):
        print(f"WARNING: {a} reads {b}'s outputs; launch them separately (--only {b}, then --only {a})",
              file=sys.stderr)
    for name, sub in analyses(exp, only).items():
        mod, fn = ANALYSES[name]
        for t in getattr(_module(mod), fn)(sub):
            assert "kind" in t and "cost" in t, f"{name}: task without kind/cost: {t}"
            assert t["kind"] in KINDS, f"{name}: kind {t['kind']!r} not in run_analysis.KINDS"
            t["analysis"] = name
            t.setdefault("exp", exp["name"])
            tasks.append(t)
    tasks.sort(key=lambda t: (-t["cost"], t["kind"], str(t.get("model")), str(t.get("revision", t.get("rev"))),
                              str(t.get("out"))))
    for i, t in enumerate(tasks):
        t["task_id"] = i
    outs = [t["out"] for t in tasks if t.get("out")]
    dup = {o for o in outs if outs.count(o) > 1}
    assert not dup, f"several tasks would write the same directory: {sorted(dup)[:3]}"
    return tasks


def _blocks(exp: dict, only=None) -> list[dict]:
    seen, out = set(), []
    for sub in analyses(exp, only).values():
        for b in sub.get("blocks", []):
            key = json.dumps(b.get("models"), sort_keys=True)
            if key not in seen:
                seen.add(key)
                out.append(b)
    return out


def check(exp: dict, live: bool = False, only=None, allow_missing: bool = False) -> int:
    """Revisions exist (configs/refs), modules import, the plan builds, behaviour sources are finished (unless
    allow_missing). Returns the number of problems."""
    from repetition.run_sweep import check as check_revs
    bad = check_revs({"blocks": _blocks(exp, only)}, live)
    for name in analyses(exp, only):
        mod, fn = ANALYSES[name]
        try:
            getattr(_module(mod), fn)
            print(f"analysis {name}: {mod}.{fn} ok")
        except (ModuleNotFoundError, AttributeError) as e:
            print(f"analysis {name}: MISSING ({e})")
            bad += 1
    try:
        ts = plan(exp, only)
    except Exception as e:      # noqa: BLE001 - check reports every problem it can, then fails
        print(f"plan FAILED: {type(e).__name__}: {e}")
        return bad + 1
    for a, b in dependency_conflicts(analyses(exp, only)):
        print(f"analysis {a} reads the outputs of {b}: launch them separately (--only {b}, then --only {a})")
        bad += 1
    from repetition.core.io import is_done
    srcs = {t["source"]["dir"] for t in ts if isinstance(t.get("source"), dict)}
    srcs |= {c["dir"] for t in ts for c in t.get("compare") or []}
    srcs |= _behavior_sources(ts)
    if srcs:
        n_done = sum(is_done(_local(s)) for s in srcs)
        print(f"behaviour sources: {n_done}/{len(srcs)} finished" + ("" if n_done == len(srcs) else
                                                                     " (tasks with missing sources would fail)"))
        if n_done < len(srcs) and not allow_missing:
            bad += 1
    done = sum(bool(t.get("out")) and is_done(_local(t["out"])) for t in ts)
    kinds = {}
    for t in ts:
        kinds[t["kind"]] = kinds.get(t["kind"], 0) + 1
    print(f"{len(ts)} tasks {kinds}, {done} already done, cost {sum(t['cost'] for t in ts):.1f}")
    return bad


def _behavior_sources(ts: list[dict]) -> set:
    """Behaviour run dirs of tasks that name them via `behavior` (repetition.ablate: ablate / topk).
    A run that cannot be found yet counts as a missing source ('missing:' + what was looked for)."""
    out = set()
    seen = set()
    for t in ts:
        beh = t.get("behavior")
        if not isinstance(beh, dict) or not t.get("model"):
            continue
        key = (json.dumps(beh, sort_keys=True), t["model"], t.get("rev", t.get("revision")), t.get("dtype"))
        if key in seen:
            continue
        seen.add(key)
        out.add(_find_behavior(beh, *key[1:]))
    return out


def _find_behavior(beh: dict, model: str, rev: str, dtype: str) -> str:
    import repetition.ablate as ab
    try:
        return str(ab.find_behavior_dir(beh, model, rev, dtype))
    except FileNotFoundError:
        return f"missing:{beh.get('exp')}/{model}/{rev}/{beh.get('dtype', dtype)}"


def stage(tasks: list[dict]):
    from repetition.core.arch import load_spec
    from repetition.core.load import stage as stage_one
    todo = list(dict.fromkeys((t["model"], t.get("revision", t.get("rev"))) for t in tasks
                              if t.get("model")))
    for i, (m, r) in enumerate(todo):
        t0 = time.time()
        p = stage_one(load_spec(m), r)
        print(f"staged {i + 1}/{len(todo)} {m}@{r} {time.time() - t0:.0f}s {p}", flush=True)


def _label(t: dict) -> str:
    extra = [str(t[k]) for k in ("fixed_seq", "mode", "layer") if t.get(k) is not None]
    if t.get("layers"):
        a, b = t["layers"]
        extra.append(f"L{int(a):02d}-{int(b):02d}")
    elif t.get("kind") == "topk" and t.get("block"):
        extra.append(str(t["block"]))
    return f"{t['kind']} {t.get('model')}@{t.get('revision', t.get('rev'))}" + (" " + " ".join(extra) if extra else "")


def run(tasks: list[dict], shard: str):
    import gc
    import traceback

    from repetition.core.io import is_done
    i, k = map(int, shard.split("/"))
    owner = shard_of(tasks, k)
    mine = sorted([t for t in tasks if owner[t["task_id"]] == i], key=lambda t: t["task_id"])
    print(f"shard {i}/{k}: {len(mine)} tasks, cost {sum(t['cost'] for t in mine):.1f}", flush=True)
    failed = []
    for n_done, t in enumerate(mine):
        if t.get("out") and is_done(t["out"]):
            print(f"task {n_done + 1}/{len(mine)} skip (done) {_label(t)}", flush=True)
            continue
        t0 = time.time()
        try:
            _module(KINDS[t["kind"]]).run(t)
            print(f"task {n_done + 1}/{len(mine)} done {_label(t)} {time.time() - t0:.0f}s", flush=True)
        except Exception:      # noqa: BLE001 - per-task failure isolation
            failed.append(_label(t))
            print(f"task {n_done + 1}/{len(mine)} FAILED {_label(t)}", flush=True)
            traceback.print_exc()
        finally:
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
    if failed:
        print(f"FAILED tasks: {failed}", flush=True)
        sys.exit(1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "plan", "stage", "run"])
    ap.add_argument("exp", nargs="?")
    ap.add_argument("--tasks")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--only", help="comma-separated analyses of the exp to plan (default: all)")
    ap.add_argument("--allow-missing", action="store_true", help="check: do not fail on unfinished behaviour runs")
    a = ap.parse_args(argv)
    only = a.only.split(",") if a.only else None
    if a.cmd == "check":
        sys.exit(1 if check(_exp(a.exp), a.live, only, a.allow_missing) else 0)
    if a.cmd == "plan":
        for t in plan(_exp(a.exp), only):
            print(json.dumps(t))
        return
    tasks = [json.loads(l) for l in open(a.tasks)]
    stage(tasks) if a.cmd == "stage" else run(tasks, a.shard)


if __name__ == "__main__":
    main()
