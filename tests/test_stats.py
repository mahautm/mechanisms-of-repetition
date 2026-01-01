"""CPU tests for repetition/stats.py (numpy/scipy/pandas only). Run: pytest -q tests/test_stats.py"""
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats as st

from repetition.stats import (bh, bonferroni, brown_forsythe, cluster_bootstrap, km_curve, km_median, logrank,
                           mcnemar_exact, newcombe_paired, spearman_perm, split_ab, wilson)


def paired(e, f, g, h):
    """0/1 arrays with e=(1,1), f=(1,0), g=(0,1), h=(0,0) pairs."""
    a = np.array([1] * e + [1] * f + [0] * g + [0] * h)
    b = np.array([1] * e + [0] * f + [1] * g + [0] * h)
    return a, b


# ---------------------------------------------------------------- Wilson
def test_wilson_known_values():
    p, lo, hi = wilson(0, 10)
    assert p == 0 and lo == pytest.approx(0.0, abs=1e-12)
    assert hi == pytest.approx(1.96 ** 2 / (10 + 1.96 ** 2), abs=1e-12)  # 0.27754
    assert hi == pytest.approx(0.277540, abs=1e-6)
    p, lo, hi = wilson(5, 10)
    assert p == 0.5
    assert (lo, hi) == pytest.approx((0.236590, 0.763410), abs=1e-6)
    p, lo, hi = wilson(10, 10)
    assert hi == pytest.approx(1.0, abs=1e-12) and lo == pytest.approx(1 - 0.277540, abs=1e-6)


def test_wilson_empty_and_types():
    assert all(math.isnan(v) for v in wilson(0, 0))
    out = wilson(np.int64(3), np.int64(7))
    assert all(isinstance(v, float) for v in out)


def test_wilson_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.stats.proportion")
    z = st.norm.ppf(0.975)
    for k, n in [(0, 5), (1, 20), (37, 100), (999, 1000), (1300, 2000)]:
        lo, hi = sm.proportion_confint(k, n, alpha=0.05, method="wilson")
        _, a, b = wilson(k, n, z=z)
        assert (a, b) == pytest.approx((lo, hi), abs=1e-10)


# ---------------------------------------------------------------- Newcombe
def test_newcombe_regression_value():
    d, lo, hi = newcombe_paired(*paired(12, 9, 2, 21))
    assert d == pytest.approx(7 / 44)
    assert (lo, hi) == pytest.approx((0.0182077, 0.2891588), abs=1e-6)


def test_newcombe_close_to_wald_for_large_n():
    e, f, g, h = 3000, 2000, 1500, 3500
    n = e + f + g + h
    d, lo, hi = newcombe_paired(*paired(e, f, g, h))
    D = (f - g) / n
    se = math.sqrt(((f + g) / n - D ** 2) / n)
    assert d == pytest.approx(D)
    assert lo == pytest.approx(D - 1.96 * se, abs=1e-4)
    assert hi == pytest.approx(D + 1.96 * se, abs=1e-4)


def test_newcombe_properties():
    a, b = paired(7, 3, 11, 9)
    d, lo, hi = newcombe_paired(a, b)
    assert -1 <= lo < d < hi <= 1
    d2, lo2, hi2 = newcombe_paired(b, a)              # swapping sides mirrors the interval
    assert (d2, lo2, hi2) == pytest.approx((-d, -hi, -lo))
    # all ones on both sides: D = 0, interval = (-(1 - l), 1 - l) with l the Wilson lower limit of 10/10
    d, lo, hi = newcombe_paired(*paired(10, 0, 0, 0))
    assert d == 0 and hi == pytest.approx(0.277540, abs=1e-6) and lo == pytest.approx(-hi)


def test_newcombe_drops_missing_pairs_and_validates():
    a = np.array([1, 0, 1, np.nan, 1])
    b = np.array([0, 0, 1, 1, np.nan])
    assert newcombe_paired(a, b) == pytest.approx(newcombe_paired([1, 0, 1], [0, 0, 1]))
    with pytest.raises(ValueError):
        newcombe_paired([0, 2], [0, 1])
    with pytest.raises(ValueError):
        newcombe_paired([0, 1, 1], [0, 1])


# ---------------------------------------------------------------- McNemar
def test_mcnemar_known_value():
    a, b = paired(5, 10, 2, 5)                        # b10 = 10, b01 = 2
    b01, b10, p = mcnemar_exact(a, b)
    assert (b01, b10) == (2, 10)
    assert p == pytest.approx(158 / 4096, abs=1e-12)  # 2 * (1 + 12 + 66) / 2^12
    assert p == pytest.approx(st.binomtest(2, 12, 0.5).pvalue, abs=1e-12)


@pytest.mark.parametrize("f,g", [(0, 1), (3, 3), (4, 5), (0, 9), (17, 30), (100, 140)])
def test_mcnemar_vs_binomtest(f, g):
    b01, b10, p = mcnemar_exact(*paired(4, f, g, 6))
    assert (b01, b10) == (g, f)
    assert p == pytest.approx(st.binomtest(g, f + g, 0.5, alternative="two-sided").pvalue, rel=1e-9, abs=1e-15)


def test_mcnemar_no_discordant():
    assert mcnemar_exact(*paired(5, 0, 0, 5)) == (0, 0, 1.0)


# ---------------------------------------------------------------- multiplicity
def test_bh_hand_computed():
    rej, adj = bh([0.01, 0.04, 0.03, 0.005], q=0.05)
    assert adj == pytest.approx([0.02, 0.04, 0.04, 0.02])
    assert rej.tolist() == [True, True, True, True]
    rej, _ = bh([0.01, 0.04, 0.03, 0.005], q=0.03)
    assert rej.tolist() == [True, False, False, True]
    # step-up: every adjusted p equals 0.06 except the last
    rej, adj = bh([0.01, 0.02, 0.03, 0.04, 0.05, 0.5], q=0.05)
    assert adj == pytest.approx([0.06] * 5 + [0.5])
    assert not rej.any()
    rej, _ = bh([0.01, 0.02, 0.03, 0.04, 0.05, 0.5], q=0.07)
    assert rej.tolist() == [True] * 5 + [False]


def test_bh_nan_and_cap():
    rej, adj = bh([0.01, np.nan, 0.9, 0.02])          # m = 3 finite
    assert np.isnan(adj[1]) and not rej[1]
    assert adj[[0, 2, 3]] == pytest.approx([0.03, 0.9, 0.03])
    _, adj = bh([0.9, 0.95, 1.0])
    assert (adj <= 1).all()


def test_bh_matches_statsmodels():
    mt = pytest.importorskip("statsmodels.stats.multitest")
    p = np.random.default_rng(1).uniform(size=200) ** 3
    rej, adj = bh(p, q=0.05)
    r2, a2, _, _ = mt.multipletests(p, alpha=0.05, method="fdr_bh")
    assert np.allclose(adj, a2) and (rej == r2).all()


def test_bonferroni():
    rej, adj = bonferroni([0.01, 0.02, 0.5, np.nan], alpha=0.05)
    assert adj[:3] == pytest.approx([0.03, 0.06, 1.0]) and np.isnan(adj[3])
    assert rej.tolist() == [True, False, False, False]


# ---------------------------------------------------------------- cluster bootstrap
def clustered(rng, K=50, m=4, mu=0.3, sd_c=1.0, sd_e=1.0):
    c = np.repeat(np.arange(K), m)
    v = mu + rng.normal(0, sd_c, K)[c] + rng.normal(0, sd_e, K * m)
    return pd.DataFrame(dict(prompt_id=c, value=v))


def mean_value(d):
    return d.value.mean()


def test_cluster_bootstrap_basic_and_reproducible():
    df = clustered(np.random.default_rng(0))
    est, lo, hi = cluster_bootstrap(df, "prompt_id", mean_value, n_boot=1000, seed=3)
    assert est == pytest.approx(df.value.mean())
    assert lo < est < hi
    assert cluster_bootstrap(df, "prompt_id", mean_value, n_boot=1000, seed=3) == (est, lo, hi)


def test_cluster_bootstrap_coverage():
    rng = np.random.default_rng(123)
    hits = 0
    for r in range(30):
        _, lo, hi = cluster_bootstrap(clustered(rng), "prompt_id", mean_value, n_boot=300, seed=r)
        hits += lo <= 0.3 <= hi
    assert hits >= 23                                 # nominal 95%: expect about 28/30


def test_cluster_bootstrap_wider_than_row_bootstrap():
    df = clustered(np.random.default_rng(5), K=40, m=20, sd_c=1.0, sd_e=0.1)
    _, lo_c, hi_c = cluster_bootstrap(df, "prompt_id", mean_value, n_boot=500, seed=0)
    df["row"] = np.arange(len(df))
    _, lo_r, hi_r = cluster_bootstrap(df, "row", mean_value, n_boot=500, seed=0)
    assert (hi_c - lo_c) > 2 * (hi_r - lo_r)


def test_cluster_bootstrap_relabels_duplicated_clusters():
    df = pd.DataFrame(dict(prompt_id=np.repeat(np.arange(10), 2), value=np.arange(20.0)))
    seen = []

    def n_clusters(d):
        seen.append(d.prompt_id.nunique())
        return d.value.mean()

    cluster_bootstrap(df, "prompt_id", n_clusters, n_boot=50, seed=0)
    assert all(k == 10 for k in seen)                 # duplicates count as distinct clusters


# ---------------------------------------------------------------- split
def test_split_ab_golden_and_stable():
    # sha256("42:<id>") first byte parity; computed independently with hashlib
    assert "".join(split_ab(range(12))) == "ABBBAABBBBBA"
    assert "".join(split_ab([f"p{i}" for i in range(12)])) == "ABABAAABAAAB"
    assert "".join(split_ab(range(12), seed=7)) == "BBBBAABABAAB"
    assert (split_ab(np.arange(12)) == split_ab([str(i) for i in range(12)])).all()


def test_split_ab_order_and_subset_invariant():
    ids = np.arange(500)
    full = dict(zip(ids, split_ab(ids)))
    sub = ids[::-7]
    assert [full[i] for i in sub] == split_ab(sub).tolist()


def test_split_ab_balance():
    s = split_ab(range(10000))
    assert set(np.unique(s)) == {"A", "B"}
    assert (s == "A").sum() == 4930
    assert abs((s == "A").mean() - 0.5) < 0.02


# ---------------------------------------------------------------- Spearman / Brown-Forsythe
def test_spearman_perm():
    x = np.arange(20.0)
    rho, p = spearman_perm(x, x ** 3, n_perm=999, seed=0)
    assert rho == pytest.approx(1.0) and p == pytest.approx(1 / 1000)
    rho, p = spearman_perm(x, -x, n_perm=999)
    assert rho == pytest.approx(-1.0) and p == pytest.approx(1 / 1000)
    rho, p = spearman_perm([1, 2, 3, 4], [2, 4, 1, 3], n_perm=500)   # sum d^2 = 10 -> rho = 0
    assert rho == pytest.approx(0.0, abs=1e-12) and p == pytest.approx(1.0)


def test_spearman_matches_scipy_and_ties():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 5, 60).astype(float)
    y = x + rng.normal(0, 2, 60)
    y[3] = np.nan
    rho, p = spearman_perm(x, y, n_perm=2000, seed=1)
    ok = np.isfinite(y)
    ref = st.spearmanr(x[ok], y[ok])
    assert rho == pytest.approx(ref.statistic, abs=1e-12)
    assert abs(p - ref.pvalue) < 0.03 or (p < 0.002 and ref.pvalue < 0.002)
    assert spearman_perm(x, y, n_perm=500, seed=4) == spearman_perm(x, y, n_perm=500, seed=4)


def test_brown_forsythe():
    rng = np.random.default_rng(0)
    g1, g2, g3 = rng.normal(0, 1, 50), rng.normal(3, 1.5, 40), rng.normal(0, 1, 30)
    F, p = brown_forsythe(g1, g2, g3)
    ref = st.levene(g1, g2, g3, center="median")
    assert (F, p) == pytest.approx((ref.statistic, ref.pvalue))
    dev = [np.abs(g - np.median(g)) for g in (g1, g2, g3)]   # BF = one-way ANOVA on |x - median|
    assert (F, p) == pytest.approx(tuple(st.f_oneway(*dev)))
    F, p = brown_forsythe(rng.normal(0, 1, 200), rng.normal(0, 5, 200))
    assert p < 1e-6


def test_brown_forsythe_empty_group():
    F, p = brown_forsythe([1.0, 2.0, 3.0], [np.nan, np.nan])
    assert math.isnan(F) and math.isnan(p)
    assert all(math.isnan(v) for v in brown_forsythe([1.0, 2.0]))


# ---------------------------------------------------------------- survival
def test_km_tiny_example():
    c = km_curve([1, 2, 2, 3, 4], [1, 1, 0, 1, 0])
    assert c.time.tolist() == [1, 2, 3, 4]
    assert c.n_risk.tolist() == [5, 4, 2, 1]
    assert c.n_event.tolist() == [1, 1, 1, 0]
    assert c.n_censor.tolist() == [0, 1, 0, 1]
    assert c.survival.tolist() == pytest.approx([0.8, 0.6, 0.3, 0.3])
    assert km_median(c) == 3.0


def test_km_no_censoring_is_empirical_survival():
    t = np.array([5, 3, 3, 8, 1, 9, 9, 2])
    c = km_curve(t, np.ones_like(t))
    assert c.survival.tolist() == pytest.approx([(t > s).mean() for s in c.time])
    assert c.survival.iloc[-1] == 0


def test_km_all_censored():
    c = km_curve([256] * 4, [0] * 4)
    assert c.survival.tolist() == [1.0] and math.isnan(km_median(c))


def test_km_empty_and_ties():
    c = km_curve([], [])
    assert len(c) == 0 and math.isnan(km_median(c))
    c = km_curve([2, 2, 2, np.nan], [1, 0, 1, 1])      # nan duration dropped; tied event + censoring at t=2
    assert c.n_risk.tolist() == [3] and c.n_event.tolist() == [2] and c.n_censor.tolist() == [1]
    assert c.survival.tolist() == pytest.approx([1 / 3])


def test_logrank_hand_computed():
    chi2, p = logrank([1, 2, 3], [1, 1, 1], [4, 5, 6], [1, 1, 1])
    # O1 - E1 = 3 - (0.5 + 0.4 + 0.25) = 1.85; V = 0.25 + 0.24 + 0.1875 = 0.6775
    assert chi2 == pytest.approx(1.85 ** 2 / 0.6775)
    assert p == pytest.approx(st.chi2.sf(1.85 ** 2 / 0.6775, 1))
    assert logrank([4, 5, 6], [1, 1, 1], [1, 2, 3], [1, 1, 1]) == pytest.approx((chi2, p))


def test_logrank_censoring_and_null():
    # identical samples: chi2 = 0, p = 1
    d, e = [3, 5, 5, 7, 256, 256], [1, 1, 0, 1, 0, 0]
    chi2, p = logrank(d, e, d, e)
    assert chi2 == pytest.approx(0.0) and p == pytest.approx(1.0)
    # censored-only group still contributes to the risk set
    chi2, p = logrank([1, 2, 3, 4], [1, 1, 1, 1], [256] * 4, [0] * 4)
    assert chi2 > 0 and p < 0.05
    assert all(math.isnan(v) for v in logrank([256], [0], [256], [0]))
