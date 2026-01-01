import numpy as np
import pandas as pd
from repetition.token_stats import ahead, auc, c_types, cluster_ols


def _d(seed=0, n=80):
    rng, r = np.random.default_rng(seed), []
    for p in range(n):
        ty = rng.permutation(["newline", "punct"] + ["content"] * 18)
        for pos in range(20 * 10):
            c, o = divmod(pos, 20)
            q = .5 if ty[o] == "newline" else .99
            r.append(dict(prompt_id=p, cond="raw64", copied=True, pos=pos, copies_before=c, offset=o, cycle_len=20 + p % 3 * 0,
                          token_type=ty[o], word_start=True, n_prev=max(c - (o == 0), 0), q90=q, p_tok=q * .9))
    return pd.DataFrame(r)


def test_ahead_and_auc():
    h = ahead(_d(), 4, "q90", 64)
    assert len(h) == 80 and (h.n == 64).all() and np.allclose(h.h.max(), .5 ** 3 * .99 ** 61)
    assert len(ahead(_d(), 9, "q90", 64)) == 0          # too short: dropped, never shortened
    assert auc([1, 1, 0, 0], [4, 3, 2, 1]) == 1 and auc([1, 0], [1, 1]) == .5


def test_types_find_planted_effect():
    c = pd.DataFrame(c_types("x", _d()))
    c = c[(c.cond == "Natural") & (c.tokens == "all")].set_index(["dev", "type"])
    assert c.loc[("1-q90", "newline")].lo > 5 and abs(c.loc[("1-q90", "newline")].coef - .49) < .01
    assert c.loc[("1-q90", "punct")].hi < 1


def test_cluster_ols():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000); y = 1 + 2 * x + rng.normal(size=2000)
    b, se = cluster_ols(y, np.column_stack([np.ones(2000), x]), np.arange(2000))
    assert abs(b[1] - 2) < .1 and abs(se[1] - 1 / 2000 ** .5) < .004
