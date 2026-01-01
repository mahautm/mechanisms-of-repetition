"""Direct logit attribution over the stored generations (analysis `dla` of repetition.run_analysis).

For one (model, checkpoint) the greedy generations of the behaviour experiment named in the experiment file are read, the
readout positions are built (positions.build_readouts) and the contrast C is split into the contributions of every head,
MLP, bias and the embedding, with the final norm frozen at its observed scale (dla.run_dla). Nothing is generated.
The `null` condition replaces the repeated token by a random token of similar frequency, with the same competitor
(nullfix).

fixed_seq: 'none' reads each checkpoint's own generations (the paper). 'final' / 'step0' / 'intersection' teacher-force the
last / first checkpoint's generations, or keep only prompts that repeat at every checkpoint.

Output: results/dla/{exp}/{model}/{checkpoint}/{dtype}/{fixed_seq}/
  dla.parquet       one row per readout x component (ld = contribution to C; the ld of all components sum to total_ld)
  readouts.parquet  one row per readout
  skipped.parquet   prompts that gave no readout, with the reason
Experiment keys: name, behavior, dla (see DEFAULTS), blocks [{name, models, fixed_seq, dtypes}], fixed_revs.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from repetition.core.arch import load_spec

FIXED = ("none", "final", "step0", "intersection")
DEFAULTS = dict(
    decoding="greedy",                       # behaviour decoding tag whose rows are read
    conditions=["natural", "icl", "cycle_icl", "nocycle", "null"],
    fixed_conditions=["natural", "cycle_icl", "nocycle", "null"],
    ks=[0, 1, 2, 3], icl_ks=[1, 2, 3], natural_conds=["raw32", "raw64"],
    direct=False,                            # exact direct effect (de_*) as well
    drop_cols=[],                            # long-table columns not stored
    batch_size=32, token_budget=None, padding_side="left", check=True,
    dtype=None,                              # None: the behaviour run's dtype (fp32 near init)
    chunk_readouts=4000,                     # readouts per run_dla call (bounds host memory; rows streamed)
    split_seed=42, null_seed=0)
FLOAT_COLS = ("dla_ctok", "dla_ntok", "ld", "ld_all", "total_ld", "margin", "de_ctok", "de_ntok", "de_ld",
              "margin_all", "recon_err")


def _tmp_suffix() -> str:
    """Unique across hosts / containers (PIDs are namespaced per container, so os.getpid() alone collides)."""
    import socket
    import uuid
    return f".tmp{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def _data() -> Path:
    from repetition.run_sweep import DATA
    return DATA


def settings(exp: dict) -> dict:
    s = dict(DEFAULTS)
    s.update(exp.get("dla") or {})
    unknown = set(exp.get("dla") or {}) - set(DEFAULTS)
    assert not unknown, f"unknown dla settings: {sorted(unknown)}"
    return s


def _behaviours(exp: dict) -> list[str]:
    b = exp.get("behavior")
    assert b, "the DLA exp must name its behaviour experiment(s): behavior: development"
    return [b] if isinstance(b, str) else list(b)


def source_runs(exp: dict, decoding: str = "greedy") -> dict:
    """{(model, revision): [run dirs]} of the stored behaviour rows with that decoding, in the behaviour plans'
    order (exps in `behavior` order). Uses run_sweep.plan, so it works before the runs exist."""
    from repetition.core.generate import Decoding
    from repetition.run_sweep import _exp, out_dir, plan
    found: dict = {}
    for bname in _behaviours(exp):
        for t in plan(_exp(bname)):
            for d in t["decodings"]:
                if Decoding(**d).tag == decoding:
                    found.setdefault((t["model"], t["revision"]), []).append(
                        dict(dir=str(out_dir(t, decoding)), dtype=t["dtype"], n=t["n"], pool=t["pool"],
                             conditions=t["conditions"], behavior=t["exp"]))
    return found


def _pick_source(cands: list[dict], spec, rev: str, dtype: Optional[str]) -> dict:
    from repetition.run_sweep import _dtype_for
    want = dtype or _dtype_for(spec, rev, None)
    for c in cands:
        if c["dtype"] == want:
            return c
    return cands[0]


def _cost(model: str, dtype: str, n: int, n_fixed_src: int = 1) -> float:
    """Relative cost (run_sweep units: a teacher-forced pass over ~4 sequences of ~300 tokens per prompt is about a
    quarter of generating 256 tokens for 3 conditions)."""
    from repetition.run_sweep import DT_COST, SIZE
    size = next((v for k, v in SIZE.items() if f"-{k}" in model), 1.2)
    return round((0.3 + size) * DT_COST[dtype] * n * 4 * 300 / 1e6 * 0.25 + 0.01 * n_fixed_src, 3)


def out_dir(exp_name: str, model: str, rev: str, dtype: str, fixed_seq: str) -> Path:
    return _data() / "results" / "dla" / exp_name / model / rev.replace(":", "_") / dtype / fixed_seq


def tasks(exp: dict) -> list[dict]:
    """One 'dla' task per (block model, revision, dtype, fixed_seq)."""
    from repetition.run_sweep import _revisions
    st = settings(exp)
    src = source_runs(exp, st["decoding"])
    out, seen = [], set()
    for block in exp["blocks"]:
        modes = list(block.get("fixed_seq", ["none"]))
        assert set(modes) <= set(FIXED), f"fixed_seq must be in {FIXED}: {modes}"
        for mkey, sel in block["models"].items():
            spec = load_spec(mkey)
            revs = _revisions(spec, sel)
            fr = {"step0": revs[0], "final": revs[-1], **(exp.get("fixed_revs") or {}).get(mkey, {})}
            for rev in revs:
                if (mkey, rev) not in src:
                    raise KeyError(f"{mkey}@{rev}: not in behaviour exp(s) {_behaviours(exp)} "
                                   f"with decoding {st['decoding']}")
                for dt in block.get("dtypes", [st["dtype"]]):
                    s = _pick_source(src[(mkey, rev)], spec, rev, dt)
                    dtype = dt or s["dtype"]
                    for mode in modes:
                        key = (mkey, rev, dtype, mode)
                        if key in seen:
                            continue
                        seen.add(key)
                        if mode in ("final", "step0"):
                            srev = fr[mode]
                            assert (mkey, srev) in src, f"{mkey}: fixed_seq {mode} source {srev} has no stored rows"
                            sources = [_pick_source(src[(mkey, srev)], spec, srev, None)]
                            srcs_rev = [srev]
                        else:
                            sources, srcs_rev = [s], [rev]
                        compare = []
                        if mode == "intersection":
                            compare = [dict(revision=r, **_pick_source(src[(mkey, r)], spec, r, None))
                                       for r in revs]
                        out.append(dict(
                            kind="dla", exp=exp["name"], block=block["name"], model=mkey, revision=rev, dtype=dtype,
                            fixed_seq=mode, source=dict(revision=srcs_rev[0], **sources[0]), compare=compare,
                            out=str(out_dir(exp["name"], mkey, rev, dtype, mode)), settings=st,
                            cost=_cost(mkey, dtype, sources[0]["n"], len(compare))))
    _finish(out)
    return out


def _finish(out: list[dict]):
    out.sort(key=lambda t: (-t["cost"], t["model"], t["revision"], t.get("fixed_seq", "")))
    for i, t in enumerate(out):
        t["task_id"] = i
    dirs = [t["out"] for t in out]
    assert len(dirs) == len(set(dirs)), "two dla tasks would write the same directory"


# ------------------------------------------------------------------------------------------------- run
def _load_rows(src: dict) -> tuple[list[dict], dict]:
    from repetition.attribution.positions import load_run
    from repetition.core.io import is_done
    if not is_done(src["dir"]):
        raise FileNotFoundError(f"behaviour run not finished: {src['dir']}")
    return load_run(src["dir"])


def repeating_pairs(rows: list[dict], eos_id: Optional[int], natural_conds) -> set:
    """{(prompt_id, cond)} whose (EOS-cut) generation repeats by the paper's criterion with a describable loop."""
    from repetition.core.detect import cut_at_eos, describe_loop, paper_repeats
    keep = set()
    for r in rows:
        if r["cond"] not in natural_conds:
            continue
        g, _ = cut_at_eos(r["gen"], eos_id)
        if paper_repeats(g) and describe_loop(g)[0] > 0:
            keep.add((int(r["prompt_id"]), r["cond"]))
    return keep


def build_for_task(task: dict, tok, spec, vocab_size: int):
    """Readouts for one task (model-independent apart from the tokenizer). Returns (Readouts, info dict)."""
    from repetition.attribution.positions import build_readouts, prompt_ids, token_counts
    from repetition.core.prompts import load_pool
    st = {**DEFAULTS, **task.get("settings", {})}
    src = task["source"]
    rows, smeta = _load_rows(src)
    pool = load_pool(_data() / src["pool"], src["n"])
    conds = list(dict.fromkeys(list(src.get("conditions") or []) + list(st["natural_conds"]) + ["icl"]))
    conds = [c for c in conds if c in ("raw32", "raw64", "icl")]
    prompts = prompt_ids(tok, pool, conds, spec.add_bos)
    counts = token_counts(prompts.values(), vocab_size)     # same pool -> same null bins for every task
    bos = [tok.bos_token_id] if spec.add_bos and tok.bos_token_id is not None else []
    info = dict(source_dir=src["dir"], source_revision=src["revision"], source_rev_sha=smeta.get("rev_sha"))
    conditions = list(st["conditions"] if task["fixed_seq"] == "none" else st["fixed_conditions"])
    if task["fixed_seq"] == "intersection":
        keep = None
        for c in task["compare"]:
            crows, _ = _load_rows(c)
            k = repeating_pairs(crows, tok.eos_token_id, st["natural_conds"])
            keep = k if keep is None else keep & k
        rows = [r for r in rows if (int(r["prompt_id"]), r["cond"]) in keep]
        info.update(intersection_pairs=len(keep), compared=[c["revision"] for c in task["compare"]])
    ro = build_readouts(rows, prompts, eos_id=tok.eos_token_id, bos=bos, vocab_size=vocab_size, ks=st["ks"],
                        icl_ks=st["icl_ks"], natural_conds=st["natural_conds"], conditions=conditions,
                        counts=counts, seed=st["null_seed"])
    ro.counts = counts                                       # for nullfix.redraw_null_collisions (run_task)
    return ro, info


def _chunks(table: pd.DataFrame, n: int):
    """Readout subsets of about n readouts; all readouts of one sequence stay in one chunk."""
    cur, size = [], 0
    for _, g in table.groupby("seq_idx", sort=True):
        cur.append(g)
        size += len(g)
        if size >= n:
            yield pd.concat(cur)
            cur, size = [], 0
    if cur:
        yield pd.concat(cur)


class _ParquetSink:
    """Streams DataFrame chunks into one zstd parquet (atomic: tmp file + os.replace on close)."""

    def __init__(self, path: Path):
        self.path, self.tmp = Path(path), Path(path).with_name(Path(path).name + _tmp_suffix())
        self.writer, self.rows = None, 0

    def write(self, df: pd.DataFrame):
        import pyarrow as pa
        import pyarrow.parquet as pq
        for c in df.columns:
            if isinstance(df[c].dtype, pd.CategoricalDtype):
                df[c] = df[c].astype(str)
            elif c in FLOAT_COLS:
                df[c] = df[c].astype(np.float32)
        t = pa.Table.from_pandas(df, preserve_index=False)
        if self.writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = pq.ParquetWriter(self.tmp, t.schema, compression="zstd")
        else:
            t = t.select(self.writer.schema.names).cast(self.writer.schema)
        self.writer.write_table(t, row_group_size=1 << 20)
        self.rows += len(df)

    def close(self):
        if self.writer is not None:
            self.writer.close()
            os.replace(self.tmp, self.path)


def _decorate(df: pd.DataFrame, task: dict, meta: dict, info: dict, split: dict) -> pd.DataFrame:
    df = df.rename(columns={"mismatch": "argmax_mismatch"})
    front = dict(model=task["model"], revision=task["revision"], step=meta.get("step"), fixed_seq=task["fixed_seq"],
                 source_revision=info["source_revision"])
    for i, (k, v) in enumerate(front.items()):
        df.insert(i, k, v)
    df.insert(df.columns.get_loc("prompt_id") + 1, "split", df.prompt_id.map(split).astype(str))
    if "step" in df.columns:
        df["step"] = df["step"].astype("float64")
    return df


def _write_table(path: Path, df: pd.DataFrame):
    tmp = path.with_name(path.name + _tmp_suffix())
    df.to_parquet(tmp, compression="zstd", index=False)
    os.replace(tmp, path)


def run_task(task: dict, model, tok, meta: dict, spec) -> dict:
    """The body of run() with a loaded model (tests call this with a tiny model)."""
    import torch

    from repetition.attribution.dla import readout_table, run_dla
    from repetition.core.io import mark_done
    from repetition.stats import split_ab
    st = {**DEFAULTS, **task.get("settings", {})}
    out = Path(task["out"])
    out.mkdir(parents=True, exist_ok=True)
    V = int(meta.get("vocab") or model.config.vocab_size)
    t0 = time.time()
    ro, info = build_for_task(task, tok, spec, V)
    if (ro.table.condition == "null").any():                 # nulls must share the natural competitor (nullfix)
        from repetition.attribution.nullfix import fix_null_competitors
        ro.table, nf = fix_null_competitors(model, spec, tok, ro.seqs, ro.table, ro.counts, st["null_seed"],
                                            batch_size=st["batch_size"], token_budget=st["token_budget"],
                                            padding_side=st["padding_side"])
        info.update(nf)
    pids = ro.table.prompt_id.unique()
    split = dict(zip(pids, split_ab(pids, st["split_seed"])))
    sink = _ParquetSink(out / "dla.parquet")
    rtabs = []
    for chunk in _chunks(ro.table, st["chunk_readouts"]):
        kw = dict(batch_size=st["batch_size"], token_budget=st["token_budget"], padding_side=st["padding_side"],
                  check=st["check"])
        df = run_dla(model, spec, tok, ro.seqs, chunk, direct=st["direct"], **kw)
        rtabs.append(readout_table(df))
        if len(df):
            sink.write(_decorate(df.drop(columns=[c for c in st["drop_cols"] if c in df.columns]), task, meta,
                                 info, split))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    sink.close()
    summary = dict(rows=sink.rows, readouts=len(ro.table), skipped=len(ro.skipped), seconds=round(time.time() - t0, 1))
    if rtabs:
        rt = pd.concat(rtabs, ignore_index=True)
        rt = ro.table.drop(columns=["ctok", "stored_tok", "prompt_id", "cond", "condition", "k", "pos"]).merge(
            rt, on="readout_id", how="left")
        rt = _decorate(rt, task, meta, info, split)
        rt["cycle_toks"] = rt.cycle_toks.map(lambda x: list(map(int, x)))
        _write_table(out / "readouts.parquet", rt)
        from repetition.attribution.nullfix import null_competitor_mismatch
        summary["null_competitor_mismatch"] = null_competitor_mismatch(rt)
        summary.update(mismatch_rate={c: round(float(g.argmax_mismatch.mean()), 4)
                                      for c, g in rt.groupby("condition")},
                       readouts_per_condition=rt.condition.value_counts().to_dict(),
                       max_recon_err=float(rt.recon_err.max()) if len(rt) else None)
    _write_table(out / "skipped.parquet", ro.skipped.assign(model=task["model"], revision=task["revision"],
                                                             fixed_seq=task["fixed_seq"]))
    summary["skipped_reasons"] = {str(k): int(v) for k, v in
                                  ro.skipped.reason.str.split(" ").str[0].value_counts().items()}
    mark_done(out, **summary, **info, task=task,
              **{k: meta.get(k) for k in ("model", "hf_id", "revision", "step", "tokens", "rev_sha", "dtype",
                                          "code_sha", "n_layers", "n_heads", "d_model")},
              gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu")
    return summary


def run(task: dict) -> None:
    import torch

    from repetition.core.io import is_done
    from repetition.core.load import load
    assert task["kind"] == "dla", task["kind"]
    if is_done(task["out"]):
        print(f"{task['kind']} skip (done) {task['model']}@{task['revision']} {task['fixed_seq']}", flush=True)
        return
    spec = load_spec(task["model"])
    model, tok, meta = load(spec, task["revision"], task["dtype"])
    try:
        s = run_task(task, model, tok, meta, spec)
        print(f"{task['kind']} {task['model']}@{task['revision']} {task['dtype']} {task['fixed_seq']}: "
              f"{s['readouts']} readouts, {s['rows']} rows, mismatch {s.get('mismatch_rate')}, "
              f"recon {s.get('max_recon_err')}, {s['seconds']}s", flush=True)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
