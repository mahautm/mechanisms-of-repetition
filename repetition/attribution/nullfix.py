"""Null readouts that share their paired natural readout's competitor (fix for positions.build_readouts).

positions.build_readouts draws the null token from the natural ctok's frequency bin excluding only the cycle tokens,
and sets excl_tok = the natural ctok. dla.run_dla / ablate then take the null competitor as
    ntok_null = argmax_v real_logits[v],  v not in {null ctok, natural ctok}.
That equals the natural competitor ntok_nat = argmax_v, v != natural ctok, EXCEPT when the null token itself is
ntok_nat (about 4% of null readouts on real data, more in the high-frequency bins): then the null row's competitor
is the runner-up and the paired contrast LD_natural - LD_null is not DLA[ctok] - DLA[null].

This module, applied after build_readouts and before run_dla / the ablation (one clean forward over the sequences
that carry natural readouts paired with a null), computes ntok_nat from the real logits and redraws every colliding
null token from the same frequency bin, excluding the cycle tokens AND ntok_nat (deterministic RNG keyed on
(seed, 'null-redraw', prompt_id, cond, k)). With null ctok != ntok_nat the null competitor is ntok_nat again (up to
exact ties). Columns added to the table: null_redrawn (bool), nat_ntok (int; -1 for non-null rows) so callers can
verify the competitor after the run (null_competitor_mismatch()).


  natural_competitors(model, spec, tok, seqs, table, ...) -> {natural readout_id: ntok}
  redraw_null_collisions(table, nat_ntok, counts, seed=0) -> (table, n_redrawn)
  fix_null_competitors(model, spec, tok, seqs, table, counts, seed=0, ...) -> (table, info)
  null_competitor_mismatch(readout_table_with_ntok) -> int
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import torch

from repetition.core.arch import ModelSpec, get_module

from .positions import _rng, freq_matched_token


@torch.no_grad()
def natural_competitors(model, spec: ModelSpec, tok, seqs, table: pd.DataFrame, *, batch_size: int = 16,
                        token_budget: Optional[int] = None, padding_side: str = "left") -> dict:
    """{readout_id: ntok} for the natural readouts that a null row points to (pair_readout): argmax of the real
    logits over v not in {ctok, excl_tok} (dla.run_dla's rule). One plain forward per batch of sequences, each
    truncated after its last needed position."""
    from repetition.core.generate import batches_by_length

    from .capture import pad_batch
    if not len(table) or "pair_readout" not in table.columns:
        return {}
    need_ids = set(table.pair_readout[(table.condition == "null") & (table.pair_readout >= 0)].astype(int))
    nat = table[table.readout_id.isin(need_ids)]
    if nat.empty:
        return {}
    unembed = get_module(model, spec.paths["unembed"])
    dev = next(model.parameters()).device
    by_seq = nat.groupby("seq_idx").indices
    sidx = list(by_seq)
    lengths = [int(nat.pos.iloc[by_seq[s]].max()) + 1 for s in sidx]
    out = {}
    for bidx in batches_by_length(lengths, batch_size, 0, token_budget):
        ids, am, pos, offs = pad_batch([seqs[sidx[j]][: lengths[j]] for j in bidx], tok.pad_token_id,
                                       padding_side, dev)
        hid = model.base_model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False).last_hidden_state
        rows, cols, rids, ex = [], [], [], []
        for bj, j in enumerate(bidx):
            for ri in by_seq[sidx[j]]:
                r = nat.iloc[ri]
                rows.append(bj)
                cols.append(offs[bj] + int(r.pos))
                rids.append(int(r.readout_id))
                ex.append((int(r.ctok), int(r.excl_tok) if "excl_tok" in nat.columns else int(r.ctok)))
        lg = unembed(hid[torch.tensor(rows, device=dev), torch.tensor(cols, device=dev)]).float()
        for i, (a, b) in enumerate(ex):
            lg[i, a] = float("-inf")
            lg[i, b] = float("-inf")
        for rid, nt in zip(rids, lg.argmax(-1).cpu().numpy()):
            out[rid] = int(nt)
    return out


def redraw_null_collisions(table: pd.DataFrame, nat_ntok: dict, counts: np.ndarray, seed: int = 0):
    """Null rows whose ctok == the paired natural ntok get a new frequency-matched token (cycle tokens and the
    natural ntok excluded). Returns (new table with null_redrawn / nat_ntok columns, number redrawn)."""
    t = table.copy()
    t["null_redrawn"] = False
    t["nat_ntok"] = -1
    if not len(t):
        return t, 0
    by_id = t.set_index("readout_id", drop=False)
    n = 0
    for i in np.flatnonzero((t.condition == "null").to_numpy()):
        pr = int(t.pair_readout.iat[i])
        if pr not in nat_ntok:
            continue
        nt = nat_ntok[pr]
        t.iat[i, t.columns.get_loc("nat_ntok")] = nt
        if int(t.ctok.iat[i]) != nt:
            continue
        nat = by_id.loc[pr]
        excl = set(int(x) for x in (nat.cycle_toks if nat.cycle_toks is not None else [])) | {nt, int(nat.ctok)}
        rng = _rng(seed, "null-redraw", int(nat.prompt_id), nat.cond, int(nat.k))
        t.iat[i, t.columns.get_loc("ctok")] = freq_matched_token(int(nat.ctok), counts, excl, rng)
        t.iat[i, t.columns.get_loc("null_redrawn")] = True
        n += 1
    return t, n


def fix_null_competitors(model, spec: ModelSpec, tok, seqs, table: pd.DataFrame, counts: np.ndarray, seed: int = 0,
                         **kw):
    """natural_competitors + redraw_null_collisions. Returns (table, info: n_null, null_redrawn)."""
    nat = natural_competitors(model, spec, tok, seqs, table, **kw)
    t, n = redraw_null_collisions(table, nat, counts, seed)
    return t, dict(n_null=int((t.condition == "null").sum()) if len(t) else 0, null_redrawn=int(n))


def null_competitor_mismatch(rt: pd.DataFrame) -> int:
    """Number of null readouts whose competitor (ntok, from the run) differs from the paired natural readout's
    ntok, in a readout-level table with readout_id, condition, pair_readout, ntok."""
    if not len(rt) or "pair_readout" not in rt.columns:
        return 0
    nt = rt.set_index("readout_id").ntok
    nl = rt[(rt.condition == "null") & (rt.pair_readout >= 0)]
    nat = nl.pair_readout.map(nt)
    ok = nat.notna()
    return int((nl.ntok[ok].to_numpy() != nat[ok].to_numpy()).sum())
