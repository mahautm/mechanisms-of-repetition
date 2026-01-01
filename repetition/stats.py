"""Statistics.

Unit = prompt throughout.

  wilson(k, n)                       rate + Wilson score CI
  newcombe_paired(a, b)              CI for p(a) - p(b), paired 0/1 (Newcombe 1998, method 10)
  mcnemar_exact(a, b)                exact two-sided McNemar on paired 0/1 -> (b01, b10, p)
  bh(p, q) / bonferroni(p, alpha)    multiplicity -> (reject, adjusted p)
  cluster_bootstrap(df, col, fn)     percentile CI resampling clusters (prompts) with replacement
  split_ab(ids, seed=42)             stable 50/50 prompt split (sha256, not python hash())
  spearman_perm(x, y)                Spearman rho with a permutation p (faithfulness check)
  brown_forsythe(*groups)            Levene test with median centring
  km_curve / km_median / logrank     time-to-cycle (censored at generation length)
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from scipy import stats as _st


# ---------------------------------------------------------------- proportions
def wilson(k, n, z=1.96):
    """Wilson score interval. Returns (p, lo, hi) as floats; all nan for n == 0."""
    n = int(n)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    k = float(k)
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(max(p * (1 - p), 0.0) / n + z ** 2 / (4 * n ** 2)) / den
    return float(p), float(max(c - h, 0.0)), float(min(c + h, 1.0))


def _paired(a, b):
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError(f"paired arrays differ in length: {a.shape} vs {b.shape}")
    ok = np.isfinite(a) & np.isfinite(b)           # pairs with a missing side are dropped
    a, b = a[ok], b[ok]
    if not np.all(np.isin(a, (0, 1))) or not np.all(np.isin(b, (0, 1))):
        raise ValueError("paired arrays must be 0/1")
    return a.astype(bool), b.astype(bool)


def _table(a, b):
    """2x2 counts: e = (1,1), f = (1,0), g = (0,1), h = (0,0)."""
    a, b = _paired(a, b)
    e = int(np.sum(a & b))
    f = int(np.sum(a & ~b))
    g = int(np.sum(~a & b))
    h = int(np.sum(~a & ~b))
    return e, f, g, h


def newcombe_paired(a, b, z=1.96):
    """CI for the difference of paired proportions p(a) - p(b), Newcombe (1998) method 10
    (Wilson score limits of each margin combined with the phi correlation, no continuity correction).
    Returns (diff, lo, hi); all nan if there are no complete pairs."""
    e, f, g, h = _table(a, b)
    n = e + f + g + h
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p1, l1, u1 = wilson(e + f, n, z)
    p2, l2, u2 = wilson(e + g, n, z)
    d = (f - g) / n
    A = float(e + f) * (g + h) * (e + g) * (f + h)
    phi = 0.0 if A == 0 else (e * h - f * g) / np.sqrt(A)
    dl2 = (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2
    du2 = (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2
    lo = d - np.sqrt(max(dl2, 0.0))
    hi = d + np.sqrt(max(du2, 0.0))
    return float(d), float(max(lo, -1.0)), float(min(hi, 1.0))


def mcnemar_exact(a, b):
    """Exact two-sided McNemar test on paired 0/1 outcomes (binomial test of the discordant pairs, p=1/2).
    Returns (b01, b10, p) with b01 = #(a=0, b=1), b10 = #(a=1, b=0); p = 1 when there are no discordant pairs."""
    _, f, g, _ = _table(a, b)
    b01, b10 = g, f
    m = b01 + b10
    if m == 0:
        return 0, 0, 1.0
    p = min(1.0, 2.0 * float(_st.binom.cdf(min(b01, b10), m, 0.5)))
    return b01, b10, p


# ---------------------------------------------------------------- multiplicity
def _bh_numpy(p):
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order] * m / np.arange(1, m + 1)
    adj_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.minimum(adj_sorted, 1.0)
    return adj


def bh(pvals, q=0.05):
    """Benjamini-Hochberg step-up FDR. Returns (reject bool array, BH-adjusted p).
    Non-finite p-values are excluded from the family (m counts finite ones only): reject False, adjusted nan.
    Pure numpy (identical to statsmodels multipletests(method='fdr_bh'), which the tests check)."""
    p = np.asarray(pvals, dtype=float).ravel()
    adj = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        adj[ok] = _bh_numpy(p[ok])
    reject = np.zeros(p.shape, dtype=bool)
    reject[ok] = adj[ok] <= q
    return reject, adj


def bonferroni(pvals, alpha=0.05):
    """Bonferroni. Returns (reject bool array, adjusted p = min(m p, 1)); non-finite p excluded as in bh()."""
    p = np.asarray(pvals, dtype=float).ravel()
    ok = np.isfinite(p)
    adj = np.full(p.shape, np.nan)
    adj[ok] = np.minimum(p[ok] * ok.sum(), 1.0)
    reject = np.zeros(p.shape, dtype=bool)
    reject[ok] = adj[ok] <= alpha
    return reject, adj


# ---------------------------------------------------------------- bootstrap
def cluster_bootstrap(df: pd.DataFrame, cluster_col: str, stat_fn, n_boot=10000, seed=0, alpha=0.05,
                      relabel=True):
    """Percentile bootstrap CI resampling whole clusters (e.g. prompt_id) with replacement.

    stat_fn(df) -> scalar. With relabel=True, a cluster drawn twice gets two distinct labels in
    `cluster_col` (0..K-1), so stat_fn that pivots/groups by cluster sees two clusters, not one merged.
    Returns (est, lo, hi): est = stat_fn(df) on the original data; nan replicates are ignored."""
    est = float(stat_fn(df))
    idx_by_cluster = list(df.groupby(cluster_col, sort=True).indices.values())
    K = len(idx_by_cluster)
    if K == 0:
        return est, float("nan"), float("nan")
    sizes = np.array([len(i) for i in idx_by_cluster])
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, K, size=K)
        rows = np.concatenate([idx_by_cluster[j] for j in pick])
        d = df.iloc[rows]
        if relabel:
            d = d.copy()
            d[cluster_col] = np.repeat(np.arange(K), sizes[pick])
        boots[i] = stat_fn(d)
    lo, hi = np.nanquantile(boots, [alpha / 2, 1 - alpha / 2])
    return est, float(lo), float(hi)


# ---------------------------------------------------------------- split of the prompts
def split_ab(ids, seed=42):
    """Deterministic 50/50 split: 'A' or 'B' per id from sha256(f"{seed}:{id}").
    Depends only on (seed, str(id)), so it is stable across runs, machines, processes and across
    checkpoints with different prompt subsets (unlike python hash(), which is salted per process).
    The split is ~50/50 in expectation, not exactly balanced. Ids are stringified: 5 and '5' agree,
    5.0 does not."""
    ids = np.asarray(ids, dtype=object).ravel()
    bits = np.fromiter((hashlib.sha256(f"{seed}:{i}".encode()).digest()[0] & 1 for i in ids),
                       dtype=np.int8, count=len(ids))
    return np.where(bits == 0, "A", "B")


# ---------------------------------------------------------------- correlation / variance
def spearman_perm(x, y, n_perm=10000, seed=0):
    """Spearman rho with a two-sided permutation p = (1 + #{|rho_perm| >= |rho|}) / (n_perm + 1).
    Pairs with a non-finite side are dropped."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 3:
        return float("nan"), float("nan")
    rx = _st.rankdata(x)
    ry = _st.rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    sx, sy = np.sqrt(np.sum(rx ** 2)), np.sqrt(np.sum(ry ** 2))
    if sx == 0 or sy == 0:
        return float("nan"), float("nan")
    rx, ry = rx / sx, ry / sy
    rho = float(np.dot(rx, ry))
    rng = np.random.default_rng(seed)
    hits = 0
    step = max(1, 2_000_000 // n)
    for s in range(0, n_perm, step):
        k = min(step, n_perm - s)
        perm = rng.permuted(np.tile(ry, (k, 1)), axis=1)
        hits += int(np.sum(np.abs(perm @ rx) >= abs(rho) - 1e-12))
    return rho, (1 + hits) / (n_perm + 1)


def brown_forsythe(*groups):
    """Brown-Forsythe test of equal variances (Levene with median centring). Non-finite values dropped;
    (nan, nan) if fewer than two groups or any group is empty."""
    gs = [np.asarray(g, dtype=float).ravel() for g in groups]
    gs = [g[np.isfinite(g)] for g in gs]
    if len(gs) < 2 or any(len(g) == 0 for g in gs):
        return float("nan"), float("nan")
    r = _st.levene(*gs, center="median")
    return float(r.statistic), float(r.pvalue)


# ---------------------------------------------------------------- time-to-cycle
def _surv_arrays(durations, events):
    t = np.asarray(durations, dtype=float).ravel()
    e = np.asarray(events, dtype=float).ravel()
    if t.shape != e.shape:
        raise ValueError("durations and events differ in length")
    ok = np.isfinite(t) & np.isfinite(e)      # NB: a prompt with no cycle must be passed as (gen_len, 0),
    return t[ok], e[ok].astype(bool)          # not as a nan onset, or it is dropped instead of censored


def km_curve(durations, events) -> pd.DataFrame:
    """Kaplan-Meier estimate. events: 1 = cycle onset observed, 0 = censored (no cycle by the generation length).
    One row per distinct time (events and censorings): time, n_risk, n_event, n_censor, survival
    (S just after `time`). Tied event and censoring times: events happen first (usual convention)."""
    t, e = _surv_arrays(durations, events)
    times, inv = np.unique(t, return_inverse=True)
    inv = np.asarray(inv).ravel()
    n_all = np.bincount(inv, minlength=len(times)).astype(int)
    n_event = np.bincount(inv, weights=e.astype(float), minlength=len(times)).round().astype(int)
    n_cens = n_all - n_event
    n_risk = len(t) - np.searchsorted(np.sort(t), times, side="left")      # #{t_i >= time}
    surv = np.cumprod(1.0 - n_event / n_risk)
    return pd.DataFrame(dict(time=times, n_risk=n_risk, n_event=n_event, n_censor=n_cens, survival=surv))


def km_median(curve: pd.DataFrame) -> float:
    """First time at which the KM survival is <= 0.5 (nan if never reached, e.g. heavy censoring)."""
    hit = curve.time[curve.survival <= 0.5]
    return float(hit.iloc[0]) if len(hit) else float("nan")


def logrank(d1, e1, d2, e2):
    """Two-sample log-rank test (Mantel-Cox, hypergeometric variance). Returns (chi2, p) on 1 df."""
    t1, x1 = _surv_arrays(d1, e1)
    t2, x2 = _surv_arrays(d2, e2)
    times = np.unique(np.concatenate([t1[x1], t2[x2]]))
    if len(times) == 0:
        return float("nan"), float("nan")

    def at_risk(t):
        return (len(t) - np.searchsorted(np.sort(t), times, side="left")).astype(float)

    def n_events(t, x):
        te = np.sort(t[x])
        return (np.searchsorted(te, times, side="right") - np.searchsorted(te, times, side="left")).astype(float)

    n1, n2 = at_risk(t1), at_risk(t2)
    o1, o2 = n_events(t1, x1), n_events(t2, x2)
    n, d = n1 + n2, o1 + o2
    exp1 = d * n1 / n
    with np.errstate(invalid="ignore", divide="ignore"):
        var = np.where(n > 1, d * (n1 / n) * (n2 / n) * (n - d) / (n - 1), 0.0)
    V = float(var.sum())
    if V <= 0:
        return float("nan"), float("nan")
    chi2 = float((o1.sum() - exp1.sum()) ** 2 / V)
    return chi2, float(_st.chi2.sf(chi2, 1))
