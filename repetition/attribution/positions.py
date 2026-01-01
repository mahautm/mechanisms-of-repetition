"""Readout positions from stored behaviour rows. No new generation: everything is
teacher-forced on the stored sequence (prompt + generation) or on a sequence built from the prompt.

A readout = (sequence, position pos, target ctok): the logits at pos are read, and ctok should be predicted
there. Several readouts share a sequence. Sequences carry the BOS when the model's spec has add_bos.

conditions (column `condition`; `cond` is the stored behaviour condition it comes from):
  natural    stored rows of `natural_conds` (default raw32, raw64) whose generation repeats (the paper's
             criterion, core.detect.paper_repeats) with a loop from core.detect.describe_loop (smallest period,
             earliest-starting tail). seq = prompt + gen (gen cut at EOS);
             pos_k = |prompt| + onset + k*period - 1 predicts cycle[0], k = 0..3 (k = 0 is the onset itself,
             reported separately). k whose target lies beyond the generation is skipped (listed in `skipped`).
  icl        the 32-token prompt P tiled: seq = bos + P * (max k + 1) truncated after the last target;
             pos = |bos| + k*|P| - 1 predicts P[0], k = 1..3. One per prompt (no behavioural selection).
  cycle_icl  the natural cycle tiled with no prefix (bos only): pos = |bos| + k*period - 1 predicts cycle[0],
             k = 1..3, paired with its natural row (same prompt_id, cond).
  nocycle    one argmax position per natural-condition row: a generation index m drawn (seeded by prompt_id,
             cond) from before the onset (repeating rows) or anywhere (no loop); pos = |prompt| + m - 1,
             ctok = gen[m] (the greedy token). Column `repeats` says which.
  null       one per natural readout: same sequence and position, ctok replaced by a random token from the same
             frequency bin (log2 count over the prompt pool) as the natural ctok, excluding the cycle tokens;
             excl_tok = the natural ctok, so its competitor ntok is the natural one (pair_readout links them).

Table columns (Readouts.table): readout_id, seq_idx, pos, prompt_id, cond, condition, k, ctok, stored_tok
(= seq[pos + 1]; differs from ctok only for null), excl_tok, cycle_toks (tokens excluded for the ntok_all
variant: the cycle, or the set of P's tokens for icl), period, onset, repeats, gen_len, pair_readout (-1).
Rows that could not give a readout are listed in Readouts.skipped (prompt_id, cond, condition, k, reason);
nothing is dropped silently. Argmax mismatches are recorded later by dla.run_dla (model argmax != stored_tok).

Public API
  load_run(run_dir) -> (rows, meta)                    rows.jsonl.gz + _DONE.json of one behaviour run
  prompt_ids(tok, pool, conds, add_bos) -> {(prompt_id, cond): ids}   (core.prompts.condition_ids)
  build_readouts(rows, prompts, *, eos_id, bos, vocab_size, ...) -> Readouts(seqs, table, skipped)
  token_counts(seqs, vocab_size) -> np.ndarray
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from repetition.core.detect import cut_at_eos, describe_loop, paper_repeats
from repetition.core.io import read_jsonl_gz

CONDITIONS = ("natural", "icl", "cycle_icl", "nocycle", "null")
TABLE_COLUMNS = ["readout_id", "seq_idx", "pos", "prompt_id", "cond", "condition", "k", "ctok", "stored_tok",
                 "excl_tok", "cycle_toks", "period", "onset", "repeats", "gen_len", "pair_readout"]


@dataclass
class Readouts:
    seqs: list            # list[list[int]]
    table: pd.DataFrame   # one row per readout (TABLE_COLUMNS)
    skipped: pd.DataFrame  # prompt_id, cond, condition, k, reason


def load_run(run_dir: str | Path) -> tuple[list[dict], dict]:
    d = Path(run_dir)
    meta = json.loads((d / "_DONE.json").read_text())
    return list(read_jsonl_gz(d / "rows.jsonl.gz")), meta


def prompt_ids(tok, pool: pd.DataFrame, conds: Sequence[str], add_bos: bool = False) -> dict:
    """{(prompt_id, cond): token ids} rebuilt from the pool exactly as run_sweep built them."""
    from repetition.core.prompts import condition_ids
    out = {}
    for c in conds:
        for pid, ids in zip(pool.prompt_id, condition_ids(tok, pool, c, add_bos)):
            out[(int(pid), c)] = ids
    return out


def token_counts(seqs, vocab_size: int) -> np.ndarray:
    c = np.zeros(vocab_size, dtype=np.int64)
    for s in seqs:
        np.add.at(c, np.asarray(s, dtype=np.int64), 1)
    return c


def _rng(seed: int, *key) -> np.random.Generator:
    h = hashlib.sha256(":".join(map(str, (seed,) + key)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def freq_matched_token(ctok: int, counts: np.ndarray, exclude, rng: np.random.Generator) -> int:
    """Random token whose log2(count + 1) bin equals ctok's, widening the bin until a candidate exists."""
    b = np.floor(np.log2(counts + 1)).astype(int)
    ex = np.zeros(len(counts), bool)
    ex[list(exclude)] = True
    for w in range(0, int(b.max()) + 2):
        cand = np.flatnonzero((np.abs(b - b[ctok]) <= w) & ~ex)
        if len(cand):
            return int(rng.choice(cand))
    raise ValueError("no candidate token")


def _icl_source(prompts: dict, pid: int, bos: list) -> Optional[list]:
    nb = len(bos)
    if (pid, "icl") in prompts:
        ids = prompts[(pid, "icl")][nb:]
        P = ids[: len(ids) // 2]
        assert P + P == ids, f"prompt {pid}: icl prompt is not a tiled copy"
        return P
    if (pid, "raw32") in prompts:
        return prompts[(pid, "raw32")][nb:]
    return None


def build_readouts(rows: list[dict], prompts: dict, *, eos_id: Optional[int], bos: Sequence[int] = (),
                   vocab_size: Optional[int] = None, ks: Sequence[int] = (0, 1, 2, 3),
                   icl_ks: Sequence[int] = (1, 2, 3), natural_conds: Sequence[str] = ("raw32", "raw64"),
                   conditions: Sequence[str] = CONDITIONS, counts: Optional[np.ndarray] = None,
                   seed: int = 0) -> Readouts:
    """rows: stored behaviour rows (prompt_id, cond, prompt_len, gen, ...) of ONE run (model, revision, dtype,
    decoding). prompts: {(prompt_id, cond): ids} from prompt_ids() (must include bos if the run used it).
    counts: token frequencies for the null (default: token_counts over all prompts, needs vocab_size)."""
    bos = list(bos)
    seqs, tab, skipped = [], [], []
    seq_of: dict = {}

    def add_seq(key, s):
        if key not in seq_of:
            seq_of[key] = len(seqs)
            seqs.append(list(s))
        return seq_of[key]

    def add(**r):
        r.setdefault("pair_readout", -1)
        r["readout_id"] = len(tab)
        r["stored_tok"] = seqs[r["seq_idx"]][r["pos"] + 1]
        tab.append(r)
        return r["readout_id"]

    def skip(pid, cond, condition, k, reason):
        skipped.append(dict(prompt_id=pid, cond=cond, condition=condition, k=k, reason=reason))

    assert "null" not in conditions or "natural" in conditions, "the null is paired with natural readouts"
    if "null" in conditions and counts is None:
        assert vocab_size, "the null needs vocab_size (or counts)"
        counts = token_counts(prompts.values(), vocab_size)

    natural_ids = []   # (readout_id, cycle) for the null
    for r in rows:
        cond, pid = r["cond"], int(r["prompt_id"])
        if cond not in natural_conds:
            continue
        prompt = prompts.get((pid, cond))
        if prompt is None:
            skip(pid, cond, "natural", -1, "prompt_not_rebuilt")
            continue
        if r.get("prompt_len") is not None and len(prompt) != r["prompt_len"]:
            skip(pid, cond, "natural", -1, f"prompt_len {len(prompt)} != stored {r['prompt_len']}")
            continue
        gen, _ = cut_at_eos(r["gen"], eos_id)
        period, onset, copies, cyc = describe_loop(gen)
        rep = bool(paper_repeats(gen)) and period > 0
        sid = add_seq(("nat", pid, cond), prompt + gen)
        base = dict(prompt_id=pid, cond=cond, period=period, onset=onset, repeats=rep, gen_len=len(gen))
        if "natural" in conditions:
            if not rep:
                skip(pid, cond, "natural", -1, "no_cycle")
            for k in (ks if rep else ()):
                g = onset + k * period
                if g >= len(gen):
                    skip(pid, cond, "natural", k, "k_beyond_generation")
                    continue
                assert gen[g] == cyc[0]
                rid = add(seq_idx=sid, pos=len(prompt) + g - 1, condition="natural", k=k, ctok=int(cyc[0]),
                          excl_tok=int(cyc[0]), cycle_toks=sorted(set(cyc)), **base)
                natural_ids.append((rid, cyc))
        if "cycle_icl" in conditions and rep:
            n = max(icl_ks) * period + 1
            cs = add_seq(("cyc", pid, cond), bos + (cyc * (max(icl_ks) + 1))[:n])
            for k in icl_ks:
                add(seq_idx=cs, pos=len(bos) + k * period - 1, condition="cycle_icl", k=k, ctok=int(cyc[0]),
                    excl_tok=int(cyc[0]), cycle_toks=sorted(set(cyc)), **base)
        if "nocycle" in conditions:
            cand = range(onset) if period > 0 else range(len(gen))
            if len(cand) == 0:
                skip(pid, cond, "nocycle", 0, "no_precycle_position")
            else:
                m = int(_rng(seed, "nocycle", pid, cond).integers(len(cand)))
                add(seq_idx=sid, pos=len(prompt) + m - 1, condition="nocycle", k=0, ctok=int(gen[m]),
                    excl_tok=int(gen[m]), cycle_toks=[], **base)

    if "icl" in conditions:
        done = set()
        for r in rows:
            pid = int(r["prompt_id"])
            if pid in done:
                continue
            done.add(pid)
            P = _icl_source(prompts, pid, bos)
            if not P:
                skip(pid, "icl", "icl", -1, "prompt_not_rebuilt")
                continue
            n = max(icl_ks) * len(P) + 1
            s = add_seq(("icl", pid), bos + (P * (max(icl_ks) + 1))[:n])
            for k in icl_ks:
                add(seq_idx=s, pos=len(bos) + k * len(P) - 1, prompt_id=pid, cond="icl", condition="icl", k=k,
                    ctok=int(P[0]), excl_tok=int(P[0]), cycle_toks=sorted(set(P)), period=len(P), onset=0,
                    repeats=True, gen_len=0)

    if "null" in conditions:
        for rid, cyc in natural_ids:
            nat = tab[rid]
            rng = _rng(seed, "null", nat["prompt_id"], nat["cond"], nat["k"])
            nt = freq_matched_token(nat["ctok"], counts, set(cyc), rng)
            add(**{**{k: v for k, v in nat.items() if k not in ("readout_id", "stored_tok")},
                   "condition": "null", "ctok": nt, "excl_tok": nat["ctok"], "pair_readout": rid})
    table = pd.DataFrame(tab, columns=TABLE_COLUMNS)
    return Readouts(seqs, table, pd.DataFrame(skipped, columns=["prompt_id", "cond", "condition", "k", "reason"]))
