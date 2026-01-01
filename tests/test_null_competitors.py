"""CPU tests: the random-token control shares the competitor of its natural readout; prompts used for head sets."""
import numpy as np
import pandas as pd
import pytest

from repetition.attribution import build_readouts, readout_table, run_dla
from repetition.attribution.nullfix import (fix_null_competitors, natural_competitors, null_competitor_mismatch,
                                         redraw_null_collisions)
from repetition.attribution.positions import token_counts

from test_attribution import FAMS, V, Tok, _rows, tiny

PROMPTS = {(1, "raw32"): [20, 21, 22, 23], (2, "raw32"): [24, 25, 26, 27], (3, "raw32"): [28, 29, 30, 34],
           (4, "raw32"): [35, 36, 37, 38]}


def _readouts():
    P1, cyc, rows = _rows()
    prompts = dict(PROMPTS)
    prompts[(1, "raw32")] = P1
    prompts[(1, "icl")] = P1 + P1
    counts = token_counts(prompts.values(), V)
    return build_readouts(rows, prompts, eos_id=0, vocab_size=V, counts=counts), counts


@pytest.mark.parametrize("fam", FAMS)
def test_natural_competitors_match_run_dla(fam):
    m, spec = tiny(fam)
    ro, _ = _readouts()
    nat = natural_competitors(m, spec, Tok, ro.seqs, ro.table, batch_size=2)
    rt = readout_table(run_dla(m, spec, Tok, ro.seqs, ro.table, batch_size=3)).set_index("readout_id")
    assert nat and all(rt.loc[r].ntok == nt for r, nt in nat.items())


def test_forced_collision_is_redrawn_and_shares_competitor():
    m, spec = tiny("gpt_neox")
    ro, counts = _readouts()
    t = ro.table.copy()
    nat = natural_competitors(m, spec, Tok, ro.seqs, t)
    # force every null onto its natural competitor
    nl = t.condition == "null"
    t.loc[nl, "ctok"] = t.loc[nl, "pair_readout"].map(nat).to_numpy()
    bad = readout_table(run_dla(m, spec, Tok, ro.seqs, t, batch_size=3))
    bad = bad.merge(t[["readout_id", "pair_readout"]], on="readout_id")
    assert null_competitor_mismatch(bad) == nl.sum()             # the bug: a different competitor
    fixed, n = redraw_null_collisions(t, nat, counts, seed=0)
    assert n == nl.sum() and fixed.null_redrawn[nl].all() and not fixed.null_redrawn[~nl].any()
    for r in fixed[nl].itertuples():
        p = fixed.set_index("readout_id").loc[r.pair_readout]
        assert r.ctok != nat[r.pair_readout] and r.ctok not in p.cycle_toks and r.ctok != p.ctok
    good = readout_table(run_dla(m, spec, Tok, ro.seqs, fixed, batch_size=3))
    good = good.merge(fixed[["readout_id", "pair_readout"]], on="readout_id")
    assert null_competitor_mismatch(good) == 0
    # deterministic, and a no-collision table is left as is
    again, _ = redraw_null_collisions(t, nat, counts, seed=0)
    pd.testing.assert_frame_equal(fixed, again)
    clean, info = fix_null_competitors(m, spec, Tok, ro.seqs, ro.table, counts)
    assert (clean.ctok[~clean.null_redrawn] == ro.table.ctok[~clean.null_redrawn]).all()
    assert info["n_null"] == nl.sum()


def test_head_sets_are_tested_on_the_other_half(tmp_path):
    import repetition.ablate as A
    from repetition.stats import split_ab
    pool = tmp_path / "pool.parquet"
    pd.DataFrame(dict(prompt_id=np.arange(2000) * 7 + 3, pool_rank=range(2000), text32="a b", text64="a b c")).to_parquet(pool)
    task = dict(pool=str(pool), behavior=dict(n=1000), params=dict(n_ref=500, gen=dict(n=500)))
    g, info = A.gen_pool(task)
    assert (split_ab(g.prompt_id.to_numpy(), 42) == "B").all() and g.pool_rank.max() < 1000
    assert 0 < len(g) <= 500 and info["gen_n_prompts"] == len(g)
