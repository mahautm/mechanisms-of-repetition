"""Attention by token class, and head-type scores (induction, duplicate-token, previous-token, first-token).

Two analysis kinds for repetition.run_analysis (configs/exp/attention.yaml), eager attention, fp32:

attn_focus  For every head of one (model, revision): where the attention mass of the continuation positions goes,
            per prompt, on the stored greedy rows of the behaviour run (`behavior`, default the development) for the
            paired prompt set (the first n_prompts pool prompts, conditions raw64 and icl, the same prompts at
            every revision). Nothing is generated: seq = prompt + generation (cut at EOS) is teacher-forced.
head_types  Per head: induction, duplicate-token, previous-token and attention-sink scores on standard synthetic
            repeated random-token sequences and on natural text, per sequence.

What attn_focus measures (all positions, all layers and heads, the same prompts in both conditions):
  queries  q predicts seq[q+1], for every generated token (q = |prompt|-1 .. |seq|-2). Query sets (`qset`):
           gen   all of them;
           pre   looping rows only (paper criterion with a describe_loop loop, as repetition.attribution.positions;
                 for icl ANY loop, sel rep then keeps the prompt-copying ones): the tokens before the loop onset;
           loop  looping rows only: queries inside the loop whose earlier copy is exact on both the current and
                 the predicted token: src = q + 1 - period >= 1, seq[src] == seq[q+1], seq[src-1] == seq[q] (for
                 icl the earlier copy may lie in the prompt).
  masses   (keys 0..q, the attention row sums to 1; mean over the qset's queries)
           first (key 0: the sink; Pythia and OLMo-2 have no BOS, so it is the first prompt token), prompt
           (keys 1..|prompt|-1), gen (generated keys, self included), self, prev (q-1), ind (src: the token after
           the earlier copy of the current token = the induction target) and dup (src-1: the earlier copy of the
           current token; ind / dup only in qset loop), ind_any (keys k < q with seq[k-1] == seq[q]: induction
           onto ANY earlier occurrence), dup_any (k < q with seq[k] == seq[q]), cls_<class> (mass on keys 1..q of
           each token class, so first + sum cls_* = 1), top1_w (mean max weight) and top1_<class> (fraction of
           queries whose argmax key is of that class, 'first' = key 0),
           prev_cyc (qset loop: mass on the previous cycle copy = the period-long span of keys
           max(1, src-period+1) .. src ending at the induction target; key 0 is left to `first`) and cur_cyc (qset
           loop: mass on the current cycle so far = keys src+1 .. q, self included).
  classes  content vs function words come from a closed-class word list. Tokens are decoded one by one; newline (any '\\n' / '\\r'), ws (whitespace only),
           number, sent_end (. ! ? with closing quotes/brackets), punct (only punctuation/symbols), function (a
           closed-class English word list FUNCTION_WORDS + clitics, only when the token starts a word, i.e. has a
           leading space or follows a non-letter token, and the next token does not continue the word), content
           (any other token with letters, incl. word pieces), other (special tokens, undecodable bytes).
  composition (prompts.parquet) comp_<class>: share of keys 1..q of each class, mean over the qset's queries
           (the denominator of a bias ratio over the same causal context); pcomp_<class>: share over the prompt
           tokens.
  summary  summary.parquet: prompt-level percentile bootstrap (n_boot, seed) per group (cond, qset, sel), per head
           (layer, head), per layer (head = -1: mean over the layer's heads) and over all heads (layer = head = -1):
           mean, lo, hi, n for every measure and ratio_<class> = mean cls_<class> / mean comp_<class> (ratio of
           means, resampled jointly). sel: all | rep | norep (the condition's own criterion: for icl the loop must
           be the prompt, collect.loop_is_prompt) | nat_rep | nat_norep (icl rows split by whether the same
           prompt's raw64 row repeats). Paired
           rows: cond = '<b>-<a>' (e.g. icl-raw64) = per-prompt difference over prompts present in both, for
           qset gen (sel all) and loop (sel both_rep).

Head-type scores (head_types; heads_seq.parquet one row per sequence x head, heads.parquet bootstrap summary):
  rand      n_rand sequences R + R, |R| = rand_len tokens drawn uniformly (seeded, identical at every revision of a
            family) from the non-special tokenizer ids: induction = mean over second-half queries q of a[q, q-T+1],
            duplicate = a[q, q-T], prev_token = a[q, q-1] over the first (random) half q >= 1, sink = a[q, 0]
            over all q >= 1.
  nat_raw64 the first n_nat pool prompts, raw64: prev_token and sink.
  nat_icl   the same prompts, icl (P + P): induction / duplicate over the second copy (last position included), prev_token and sink.

Outputs (parquet zstd, one directory per task with _DONE.json):
  {DATA}/results/attention/{exp}/{model}/{rev}/{dtype}-focus/{focus,prompts,summary}.parquet
  {DATA}/results/attention/{exp}/{model}/{rev}/{dtype}-heads/{heads_seq,heads}.parquet
"""
from __future__ import annotations

import time
import unicodedata
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch

from repetition.core.arch import load_spec
from repetition.run_sweep import DATA, DT_COST, _dtype_for, _revisions

CLASSES = ("newline", "sent_end", "punct", "number", "function", "content", "ws", "other")
C_IDX = {c: i for i, c in enumerate(CLASSES)}
_FUNC_CAND, _CLITIC = 100, 101          # base codes resolved per sequence (function vs content)
QSETS = ("gen", "pre", "loop")
MEASURES = (["first", "prompt", "gen"] + [f"cls_{c}" for c in CLASSES] +
            ["self", "prev", "ind", "dup", "ind_any", "dup_any", "top1_w"] +
            [f"top1_{c}" for c in ("first",) + CLASSES] + ["prev_cyc", "cur_cyc"])
M_IDX = {m: i for i, m in enumerate(MEASURES)}
LOOP_ONLY = ("ind", "dup", "prev_cyc", "cur_cyc")
SCORES = ("induction", "duplicate", "prev_token", "sink")
FOCUS_DEFAULTS = dict(conds=["raw64", "icl"], n_prompts=1000, batch_size=16, n_boot=1000, seed=0, alpha=0.05)
HEAD_DEFAULTS = dict(n_rand=256, rand_len=64, n_nat=500, seed=0, batch_size=32, n_boot=1000, alpha=0.05)

# Closed-class English words (determiners, pronouns, prepositions, conjunctions, auxiliaries / modals, negation,
# common adverbial particles): function words; every other word is a content word.
FUNCTION_WORDS = frozenset("""
a an the this that these those some any each every no all both either neither such what which whose whom who
whatever whichever whoever another other others
i me my mine myself you your yours yourself yourselves he him his himself she her hers herself it its itself we
us our ours ourselves they them their theirs themselves one oneself
of in on at by for with about against between into through during before after above below to from up down out
off over under upon within without among amongst across along around behind beyond near toward towards onto via
per than like since until till unto throughout despite except beside besides inside outside
and or but nor so yet if then else because although though while whilst whereas unless whether as once where
when why how there here thus hence therefore however
be am is are was were been being have has had having do does did doing will would shall should can could may
might must ought cannot
not no nor very too also just only again further more most less least much many few same own even still ever
never always often already
""".split())
CLITICS = frozenset(["'s", "'t", "'re", "'ve", "'ll", "'d", "'m", "n't", "’s", "’t", "’re", "’ve", "’ll", "’d",
                     "’m", "n’t"])
_CLOSE = set("\"')]}»”’")
_OPEN = set("\"'([{«“‘")


# ============================================================================ token classes (proxy)
def classify_string(s: str) -> int:
    """Base class of one decoded token (see the module docstring); function-word candidates get _FUNC_CAND."""
    if not s or "\ufffd" in s:
        return C_IDX["other"]
    if "\n" in s or "\r" in s:
        return C_IDX["newline"]
    st = s.strip()
    if not st:
        return C_IDX["ws"]
    low = st.lower()
    if low in CLITICS:
        return _CLITIC
    if any(ch.isdigit() for ch in st) and all(ch.isdigit() or ch in ".,:/-+%" for ch in st):
        return C_IDX["number"]
    core = st.strip("".join(_CLOSE | _OPEN))
    if core and set(core) <= set(".!?"):
        return C_IDX["sent_end"]
    if all(unicodedata.category(ch)[0] in "PS" for ch in st):
        return C_IDX["punct"]
    if st.isalpha():
        return _FUNC_CAND if low in FUNCTION_WORDS else C_IDX["content"]
    if any(ch.isalpha() for ch in st):
        return C_IDX["content"]
    return C_IDX["other"]


def token_class_table(tok, vocab_size: int):
    """(base class int16 [V], leading-whitespace bool [V]) over the model's vocabulary; ids the tokenizer does not
    know and special tokens are 'other'."""
    base = np.full(vocab_size, C_IDX["other"], dtype=np.int16)
    lead = np.zeros(vocab_size, dtype=bool)
    special = set(getattr(tok, "all_special_ids", []) or [])
    n = min(vocab_size, len(tok)) if hasattr(tok, "__len__") else vocab_size
    for i in range(n):
        if i in special:
            continue
        s = tok.decode([i])
        base[i] = classify_string(s)
        lead[i] = bool(s) and s[0].isspace()
    return base, lead


def seq_classes(ids: Sequence[int], base: np.ndarray, lead: np.ndarray) -> np.ndarray:
    """Class index (CLASSES) per position, resolving function-word candidates in context."""
    ids = np.asarray(ids, dtype=np.int64)
    b = base[ids].astype(np.int16)
    ld = lead[ids]
    alpha = (b == _FUNC_CAND) | (b == C_IDX["content"])
    prev_alpha = np.r_[False, alpha[:-1]]
    word_start = ld | ~prev_alpha
    next_cont = np.r_[alpha[1:] & ~ld[1:], False]
    out = b.copy()
    fc = b == _FUNC_CAND
    out[fc & word_start & ~next_cont] = C_IDX["function"]
    out[fc & ~(word_start & ~next_cont)] = C_IDX["content"]
    out[b == _CLITIC] = C_IDX["function"]
    return out.astype(np.int64)


# ============================================================================ focus inputs
def focus_items(rows: list[dict], prompts: dict, *, eos_id, conds: Sequence[str], icl_src: dict) -> tuple[list, list]:
    """Stored behaviour rows -> list of dicts (prompt_id, cond, ids, Lp, G, rep, rep_any, period, onset);
    rows whose prompt cannot be rebuilt (or has another length than stored) are listed in `skipped`.
    icl_src: {prompt_id: P} (the tiled half, no BOS) for the icl criterion (collect.loop_is_prompt)."""
    from repetition.collect import loop_is_prompt
    from repetition.core.detect import cut_at_eos, describe_loop, paper_repeats
    items, skipped = [], []
    for r in rows:
        cond, pid = r["cond"], int(r["prompt_id"])
        if cond not in conds:
            continue
        p = prompts.get((pid, cond))
        if p is None:
            skipped.append(dict(prompt_id=pid, cond=cond, reason="prompt_not_rebuilt"))
            continue
        if r.get("prompt_len") is not None and len(p) != int(r["prompt_len"]):
            skipped.append(dict(prompt_id=pid, cond=cond, reason="prompt_len"))
            continue
        gen, _ = cut_at_eos(r["gen"], eos_id)
        if not gen:
            skipped.append(dict(prompt_id=pid, cond=cond, reason="empty_generation"))
            continue
        period, onset, _, cyc = describe_loop(gen)
        rep_any = bool(paper_repeats(gen)) and period > 0
        rep = rep_any
        if cond == "icl":
            P = icl_src.get(pid)
            rep = rep_any and P is not None and loop_is_prompt(cyc, P)
        items.append(dict(prompt_id=pid, cond=cond, ids=list(p) + list(gen), Lp=len(p), G=len(gen), rep=bool(rep),
                          rep_any=rep_any, period=int(period), onset=int(onset)))
    return items, skipped


def query_sets(it: dict) -> tuple[np.ndarray, np.ndarray]:
    """(qmask bool [3, T] for QSETS, src int64 [T]: induction key of each loop query, -1 elsewhere)."""
    ids, Lp, T = it["ids"], it["Lp"], len(it["ids"])
    qm = np.zeros((len(QSETS), T), dtype=bool)
    src = np.full(T, -1, dtype=np.int64)
    q = np.arange(Lp - 1, T - 1)
    qm[0, q] = True
    if it["rep_any"] and it["period"] > 0:      # loop structure of any looping row (sel rep / norep split later)
        g = q - Lp + 1
        qm[1, q[g < it["onset"]]] = True
        s = q + 1 - it["period"]
        a = np.asarray(ids)
        ok = (g >= it["onset"]) & (s >= 1)
        ok[ok] &= (a[s[ok]] == a[q[ok] + 1]) & (a[s[ok] - 1] == a[q[ok]])
        qm[2, q[ok]] = True
        src[q[ok]] = s[ok]
    return qm, src


def composition(cls: np.ndarray, Lp: int, qm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """comp [3, C]: class shares of keys 1..q averaged over each qset's queries (nan if empty); pcomp [C]: class
    shares over the prompt tokens."""
    C = len(CLASSES)
    oh = np.eye(C)[cls]
    oh[0] = 0
    cs = np.cumsum(oh, 0)
    denom = np.maximum(np.arange(len(cls)), 1)[:, None]
    per_q = cs / denom
    comp = np.full((qm.shape[0], C), np.nan)
    for s in range(qm.shape[0]):
        if qm[s].any():
            comp[s] = per_q[qm[s]].mean(0)
    pcomp = np.eye(C)[cls[:Lp]].mean(0)
    return comp, pcomp


# ============================================================================ attention forward
def set_eager(model):
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation("eager")
    else:
        model.config._attn_implementation = "eager"


def _pad_right(seqs: list[list[int]], pad_id: int, device):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return ids.to(device), mask.to(device)


@torch.no_grad()
def attentions(model, seqs: list[list[int]], pad_id: int):
    """Right-padded eager forward (positions of real tokens are unaffected; pads come after every real query)."""
    dev = next(model.parameters()).device
    ids, mask = _pad_right(seqs, pad_id, dev)
    out = model(input_ids=ids, attention_mask=mask, output_attentions=True, use_cache=False)
    att = out.attentions
    assert att is not None and att[0] is not None, "no attention weights: set_eager(model) first"
    return att, ids


def _batches(lengths: list[int], batch_size: int):
    order = np.argsort(lengths, kind="stable")
    return [order[i:i + batch_size].tolist() for i in range(0, len(order), batch_size)]


@torch.no_grad()
def focus_batch(model, items: list[dict], base, lead, pad_id: int) -> np.ndarray:
    """[B, 3, L, H, M] mean over each qset's queries of every MEASURES column (nan where the qset is empty and
    for ind / dup outside qset loop)."""
    att, ids = attentions(model, [it["ids"] for it in items], pad_id)
    dev = ids.device
    B, T = ids.shape
    C = len(CLASSES)
    K = torch.zeros(B, T, 3 + C, device=dev)
    keycls = torch.zeros(B, T, dtype=torch.long, device=dev)
    src = torch.full((B, T), -1, dtype=torch.long, device=dev)
    per = torch.zeros(B, 1, 1, dtype=torch.long, device=dev)
    qm = torch.zeros(B, len(QSETS), T, device=dev)
    for b, it in enumerate(items):
        per[b] = max(int(it.get("period", 0)), 1)
        n, Lp = len(it["ids"]), it["Lp"]
        cls = torch.from_numpy(seq_classes(it["ids"], base, lead)).to(dev)
        K[b, 0, 0] = 1
        K[b, 1:Lp, 1] = 1
        K[b, Lp:n, 2] = 1
        K[b, torch.arange(1, n, device=dev), 3 + cls[1:]] = 1
        keycls[b, 1:n] = 1 + cls[1:]
        m, s = query_sets(it)
        qm[b, :, :n] = torch.from_numpy(m).float().to(dev)
        src[b, :n] = torch.from_numpy(s).to(dev)
    ar = torch.arange(T, device=dev)
    before = ar[None, :] < ar[:, None]                                  # [q, k]: k < q
    eq = ids[:, :, None] == ids[:, None, :]                            # [B, q, k]
    DA = (eq & before).float()
    eqs = torch.zeros_like(eq)
    eqs[:, :, 1:] = eq[:, :, :-1]                                      # seq[k-1] == seq[q]
    IA = (eqs & before).float()
    kk, sq = ar.view(1, 1, T), src[:, :, None]                          # [1, 1, k], [B, q, 1]
    PC = ((sq >= 0) & (kk <= sq) & (kk >= (sq - per + 1).clamp(min=1))).float()     # previous cycle copy
    CC = ((sq >= 0) & (kk > sq) & (kk <= ar.view(1, T, 1))).float()                 # current cycle so far
    nq = qm.sum(-1)                                                     # [B, S]
    L, H = len(att), att[0].shape[1]
    out = torch.full((B, len(QSETS), L, H, len(MEASURES)), float("nan"), device=dev)
    prev_i = (ar - 1).clamp(min=0)
    for l in range(L):
        a = att[l].float()                                              # [B, H, T, T]
        mk = torch.einsum("bhqk,bkc->bhqc", a, K)
        diag = a.diagonal(dim1=-2, dim2=-1)
        prev = a.gather(-1, prev_i.view(1, 1, T, 1).expand(B, H, T, 1)).squeeze(-1)
        prev[..., 0] = 0
        si = src.clamp(min=0).view(B, 1, T, 1).expand(B, H, T, 1)
        ind = a.gather(-1, si).squeeze(-1) * (src >= 0)[:, None]
        di = (src - 1).clamp(min=0).view(B, 1, T, 1).expand(B, H, T, 1)
        dup = a.gather(-1, di).squeeze(-1) * (src >= 1)[:, None]
        ia = (a * IA[:, None]).sum(-1)
        da = (a * DA[:, None]).sum(-1)
        w1, i1 = a.max(-1)
        c1 = keycls.gather(1, i1.reshape(B, -1)).reshape(B, H, T)
        oh = torch.nn.functional.one_hot(c1, 1 + C).float()
        pc = (a * PC[:, None]).sum(-1)
        cc = (a * CC[:, None]).sum(-1)
        V = torch.cat([mk, torch.stack([diag, prev, ind, dup, ia, da, w1], -1), oh,
                       torch.stack([pc, cc], -1)], -1)                  # [B, H, T, M] (MEASURES order)
        s = torch.einsum("bhqm,bsq->bshm", V, qm) / nq.clamp(min=1)[:, :, None, None]
        s[nq == 0] = float("nan")
        out[:, :, l] = s
    for m in LOOP_ONLY:
        j = M_IDX[m]
        for si_, q in enumerate(QSETS):
            if q != "loop":
                out[:, si_, :, :, j] = float("nan")
    return out.cpu().numpy()


def run_focus_items(model, items: list[dict], base, lead, pad_id: int, batch_size: int = 16,
                    progress: bool = False) -> np.ndarray:
    res = None
    bs = _batches([len(it["ids"]) for it in items], batch_size)
    t0 = time.time()
    for j, idx in enumerate(bs):
        r = focus_batch(model, [items[i] for i in idx], base, lead, pad_id)
        if res is None:
            res = np.full((len(items),) + r.shape[1:], np.nan, dtype=np.float32)
        res[idx] = r
        if progress and (j % 10 == 0 or j == len(bs) - 1):
            print(f"  focus batch {j + 1}/{len(bs)} {time.time() - t0:.0f}s", flush=True)
    return res


def focus_tables(items: list[dict], vals: np.ndarray, base, lead) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(focus: one row per prompt x cond x qset x layer x head with the MEASURES columns; prompts: one row per
    prompt x cond x qset with flags, n_q, comp_* and pcomp_*). Empty qsets are left out."""
    from repetition.stats import split_ab
    N, S, L, H, M = vals.shape
    nat = {it["prompt_id"]: it["rep"] for it in items if it["cond"] == "raw64"}
    prow, keep = [], []
    for i, it in enumerate(items):
        qm, _ = query_sets(it)
        comp, pcomp = composition(seq_classes(it["ids"], base, lead), it["Lp"], qm)
        for s, q in enumerate(QSETS):
            nq = int(qm[s].sum())
            if nq == 0:
                continue
            keep.append((i, s))
            prow.append(dict(prompt_id=it["prompt_id"], cond=it["cond"], qset=q, n_q=nq, repeats=it["rep"],
                             repeats_any=it["rep_any"], natural_repeats=nat.get(it["prompt_id"]),
                             period=it["period"], onset=it["onset"], prompt_len=it["Lp"], gen_len=it["G"],
                             **{f"comp_{c}": float(comp[s, k]) for k, c in enumerate(CLASSES)},
                             **{f"pcomp_{c}": float(pcomp[k]) for k, c in enumerate(CLASSES)}))
    pr = pd.DataFrame(prow)
    if len(pr):
        pr.insert(1, "split", split_ab(pr.prompt_id.to_numpy(), 42))
    ii = np.array([k[0] for k in keep], dtype=np.int64)
    ss = np.array([k[1] for k in keep], dtype=np.int64)
    v = vals[ii, ss].reshape(len(keep) * L * H, M)                   # rows: keep x layer x head
    df = pd.DataFrame(v.astype(np.float32), columns=list(MEASURES))
    rep = L * H
    df.insert(0, "head", np.tile(np.tile(np.arange(H, dtype=np.int16), L), len(keep)))
    df.insert(0, "layer", np.tile(np.repeat(np.arange(L, dtype=np.int16), H), len(keep)))
    df.insert(0, "qset", pd.Categorical(np.repeat([QSETS[s] for s in ss], rep), categories=list(QSETS)))
    df.insert(0, "cond", pd.Categorical(np.repeat([items[i]["cond"] for i in ii], rep)))
    df.insert(0, "prompt_id", np.repeat([items[i]["prompt_id"] for i in ii], rep).astype(np.int64))
    return df, pr


# ============================================================================ bootstrap summaries
def boot_weights(n: int, n_boot: int, seed: int) -> np.ndarray:
    """[n_boot, n] resampling counts (prompt-level bootstrap)."""
    rng = np.random.default_rng(seed)
    w = np.zeros((n_boot, n), dtype=np.float32)
    idx = rng.integers(0, n, size=(n_boot, n))
    np.add.at(w, (np.repeat(np.arange(n_boot), n), idx.ravel()), 1)
    return w


def boot_means(X: np.ndarray, n_boot: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """X [n, M] (no nan) -> (point means [M], bootstrap means [n_boot, M])."""
    n = X.shape[0]
    W = boot_weights(n, n_boot, seed)
    return X.mean(0), (W @ X.astype(np.float32)) / n


def _ci(point, boots, alpha):
    q = np.nanquantile if np.isnan(boots).any() else np.quantile
    with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)       # all-nan ratio columns
        lo, hi = q(boots, [alpha / 2, 1 - alpha / 2], axis=0)
    return point, lo, hi


def _units(L: int, H: int):
    layer = np.r_[np.repeat(np.arange(L), H), np.arange(L), -1]
    head = np.r_[np.tile(np.arange(H), L), np.full(L, -1), -1]
    return layer, head


def summarize_block(V: np.ndarray, comp: Optional[np.ndarray], measures: Sequence[str], n_boot: int, seed: int,
                    alpha: float) -> pd.DataFrame:
    """V [n, L, H, M] per-prompt values, comp [n, C] (or None) -> long table (layer, head, measure, mean, lo, hi, n)
    with per-layer (head -1) and all-head (layer = head = -1) means and, if comp, ratio_<class>."""
    n, L, H, M = V.shape
    keep = [j for j in range(M) if np.isfinite(V[..., j]).all()]
    if not keep or n == 0:
        return pd.DataFrame()
    Vk = V[..., keep]
    U = np.concatenate([Vk.reshape(n, L * H, len(keep)), Vk.mean(2), Vk.mean((1, 2))[:, None]], 1)  # [n, U, Mk]
    nU = U.shape[1]
    X = U.reshape(n, -1)
    cc = []
    if comp is not None:
        cc = [k for k in range(comp.shape[1]) if np.isfinite(comp[:, k]).all()]
        X = np.concatenate([X, comp[:, cc]], 1)
    pt, bt = boot_means(X, n_boot, seed)
    names = [measures[j] for j in keep]
    p_u, b_u = pt[:nU * len(keep)].reshape(nU, -1), bt[:, :nU * len(keep)].reshape(n_boot, nU, -1)
    mean, lo, hi = _ci(p_u, b_u, alpha)
    layer, head = _units(L, H)
    parts = [pd.DataFrame(dict(layer=np.repeat(layer, len(names)), head=np.repeat(head, len(names)),
                               measure=np.tile(names, nU), mean=mean.ravel(), lo=lo.ravel(), hi=hi.ravel()))]
    if cc:
        pc, bc = pt[nU * len(keep):], bt[:, nU * len(keep):]
        rn, ridx = [], []
        for k_, k in enumerate(cc):
            name = f"cls_{CLASSES[k]}"
            if name in names:
                rn.append((f"ratio_{CLASSES[k]}", names.index(name), k_))
        if rn:
            with np.errstate(divide="ignore", invalid="ignore"):
                rp = np.stack([p_u[:, j] / pc[k] for _, j, k in rn], 1)
                rb = np.stack([b_u[:, :, j] / bc[:, k][:, None] for _, j, k in rn], 2)
                rb[~np.isfinite(rb)] = np.nan
            m2, l2, h2 = _ci(rp, rb, alpha)
            parts.append(pd.DataFrame(dict(layer=np.repeat(layer, len(rn)), head=np.repeat(head, len(rn)),
                                           measure=np.tile([r[0] for r in rn], nU), mean=m2.ravel(),
                                           lo=l2.ravel(), hi=h2.ravel())))
    out = pd.concat(parts, ignore_index=True)
    out["n"] = n
    out[["layer", "head"]] = out[["layer", "head"]].astype(np.int16)
    for c in ("mean", "lo", "hi"):
        out[c] = out[c].astype(np.float32)
    return out


def summarize_focus(items: list[dict], vals: np.ndarray, base, lead, conds: Sequence[str], n_boot: int = 1000,
                    seed: int = 0, alpha: float = 0.05) -> pd.DataFrame:
    """summary.parquet (see the module docstring): groups (cond, qset, sel) and the paired differences."""
    N, S, L, H, M = vals.shape
    comp = np.full((N, S, len(CLASSES)), np.nan)
    for i, it in enumerate(items):
        qm, _ = query_sets(it)
        comp[i], _ = composition(seq_classes(it["ids"], base, lead), it["Lp"], qm)
    cond = np.array([it["cond"] for it in items])
    rep = np.array([it["rep"] for it in items])
    pid = np.array([it["prompt_id"] for it in items])
    nat = {it["prompt_id"]: it["rep"] for it in items if it["cond"] == "raw64"}
    natrep = np.array([nat.get(p, None) for p in pid], dtype=object)
    parts = []

    def add(rows, s, **lab):
        rows = rows[np.isfinite(vals[rows, s, 0, 0, 0])] if len(rows) else rows
        if len(rows) < 2:
            return
        d = summarize_block(vals[rows, s], comp[rows, s], MEASURES, n_boot, seed, alpha)
        if len(d):
            parts.append(d.assign(**lab))

    for c in conds:
        for s, q in enumerate(QSETS):
            base_rows = np.where(cond == c)[0]
            add(base_rows, s, cond=c, qset=q, sel="all")
            if q == "gen":
                add(base_rows[rep[base_rows]], s, cond=c, qset=q, sel="rep")
                add(base_rows[~rep[base_rows]], s, cond=c, qset=q, sel="norep")
                if c != "raw64" and "raw64" in conds:
                    add(base_rows[natrep[base_rows] == True], s, cond=c, qset=q, sel="nat_rep")    # noqa: E712
                    add(base_rows[natrep[base_rows] == False], s, cond=c, qset=q, sel="nat_norep")  # noqa: E712
            else:
                add(base_rows[rep[base_rows]], s, cond=c, qset=q, sel="rep")
    if len(conds) >= 2:
        a, b = conds[0], conds[1]
        ia = {p: i for i, (p, c) in enumerate(zip(pid, cond)) if c == a}
        ib = {p: i for i, (p, c) in enumerate(zip(pid, cond)) if c == b}
        for s, q, sel in ((0, "gen", "all"), (2, "loop", "both_rep")):
            both = [p for p in ia if p in ib and np.isfinite(vals[ia[p], s, 0, 0, 0]) and
                    np.isfinite(vals[ib[p], s, 0, 0, 0]) and (sel == "all" or (rep[ia[p]] and rep[ib[p]]))]
            if len(both) < 2:
                continue
            ra, rb = np.array([ia[p] for p in both]), np.array([ib[p] for p in both])
            d = summarize_block(vals[rb, s] - vals[ra, s], None, MEASURES, n_boot, seed, alpha)
            if len(d):
                parts.append(d.assign(cond=f"{b}-{a}", qset=q, sel=sel))
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    return out[["cond", "qset", "sel", "layer", "head", "measure", "mean", "lo", "hi", "n"]]


# ============================================================================ head-type scores
def random_repeated(n: int, length: int, ids: np.ndarray, seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    R = rng.choice(ids, size=(n, length), replace=True)
    return [list(map(int, r)) + list(map(int, r)) for r in R]


def score_specs(kind: str, n_tok: int, half: int = 0, n_bos: int = 0) -> dict:
    """{score: (q indices, k indices)} for one sequence of n_tok tokens. kind: rand (bos + R + R, |R| = half),
    nat_raw64, nat_icl (bos + P + P, |P| = half)."""
    out = {}
    q_all = np.arange(1, n_tok)
    out["sink"] = (q_all, np.zeros_like(q_all))
    if kind == "rand":
        q1 = np.arange(n_bos + 1, n_bos + half)
        out["prev_token"] = (q1, q1 - 1)
    else:
        out["prev_token"] = (q_all, q_all - 1)
    if kind in ("rand", "nat_icl") and half > 0:
        q2 = np.arange(n_bos + half, n_bos + 2 * half)
        out["induction"] = (q2, q2 - half + 1)
        out["duplicate"] = (q2, q2 - half)
    return out


@torch.no_grad()
def head_scores_batch(model, seqs: list[list[int]], specs: list[dict], pad_id: int) -> np.ndarray:
    """[B, L, H, len(SCORES)] mean attention over each score's (q, k) pairs (nan where not defined)."""
    att, ids = attentions(model, seqs, pad_id)
    dev = ids.device
    B, L, H = len(seqs), len(att), att[0].shape[1]
    out = np.full((B, L, H, len(SCORES)), np.nan, dtype=np.float32)
    for j, sc in enumerate(SCORES):
        rows = [b for b in range(B) if sc in specs[b] and len(specs[b][sc][0])]
        if not rows:
            continue
        N = max(len(specs[b][sc][0]) for b in rows)
        Q = torch.zeros(len(rows), N, dtype=torch.long)
        Kk = torch.zeros(len(rows), N, dtype=torch.long)
        Mk = torch.zeros(len(rows), N)
        for r, b in enumerate(rows):
            q, k = specs[b][sc]
            Q[r, :len(q)] = torch.from_numpy(q)
            Kk[r, :len(k)] = torch.from_numpy(k)
            Mk[r, :len(q)] = 1
        Q, Kk, Mk = Q.to(dev), Kk.to(dev), Mk.to(dev)
        bi = torch.tensor(rows, device=dev)[:, None]
        for l in range(L):
            v = att[l][bi, :, Q, Kk].float()                       # [R, N, H]
            out[rows, l, :, j] = ((v * Mk[..., None]).sum(1) / Mk.sum(1, keepdim=True)).cpu().numpy()
    return out


def run_head_seqs(model, seqs, specs, pad_id, batch_size=32) -> np.ndarray:
    res = None
    for idx in _batches([len(s) for s in seqs], batch_size):
        r = head_scores_batch(model, [seqs[i] for i in idx], [specs[i] for i in idx], pad_id)
        if res is None:
            res = np.full((len(seqs),) + r.shape[1:], np.nan, dtype=np.float32)
        res[idx] = r
    return res


def head_inputs(tok, pool: pd.DataFrame, vocab_size: int, add_bos: bool, p: dict) -> list[tuple]:
    """[(set, seq_id, ids, spec)] for the rand / nat_raw64 / nat_icl sets."""
    from repetition.core.prompts import condition_ids
    bos = [tok.bos_token_id] if add_bos and tok.bos_token_id is not None else []
    special = set(getattr(tok, "all_special_ids", []) or [])
    n_tok = min(vocab_size, getattr(tok, "vocab_size", None) or vocab_size)    # base vocab: no added tokens
    allowed = np.array([i for i in range(n_tok) if i not in special], dtype=np.int64)
    out = []
    T = int(p["rand_len"])
    for i, s in enumerate(random_repeated(int(p["n_rand"]), T, allowed, int(p["seed"]))):
        ids = bos + s
        out.append(("rand", i, ids, score_specs("rand", len(ids), T, len(bos))))
    sub = pool.sort_values("pool_rank").iloc[:int(p["n_nat"])]
    for pid, ids in zip(sub.prompt_id, condition_ids(tok, sub, "raw64", add_bos)):
        if len(ids) >= 2:
            out.append(("nat_raw64", int(pid), ids, score_specs("nat_raw64", len(ids))))
    for pid, ids in zip(sub.prompt_id, condition_ids(tok, sub, "icl", add_bos)):
        half = (len(ids) - len(bos)) // 2
        if half >= 2:
            out.append(("nat_icl", int(pid), ids, score_specs("nat_icl", len(ids), half, len(bos))))
    return out


def head_tables(inputs: list[tuple], vals: np.ndarray, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """(heads_seq: one row per sequence x layer x head, heads: bootstrap summary per set x unit x score)."""
    N, L, H, S = vals.shape
    sets = np.array([x[0] for x in inputs])
    df = pd.DataFrame(vals.reshape(N * L * H, S), columns=list(SCORES))
    df.insert(0, "head", np.tile(np.tile(np.arange(H, dtype=np.int16), L), N))
    df.insert(0, "layer", np.tile(np.repeat(np.arange(L, dtype=np.int16), H), N))
    df.insert(0, "seq_id", np.repeat([x[1] for x in inputs], L * H).astype(np.int64))
    df.insert(0, "set", pd.Categorical(np.repeat(sets, L * H)))
    parts = []
    for s in dict.fromkeys(sets):
        rows = np.where(sets == s)[0]
        d = summarize_block(vals[rows], None, SCORES, n_boot, seed, alpha)
        if len(d):
            parts.append(d.assign(set=s).rename(columns={"measure": "score"}))
    summ = pd.concat(parts, ignore_index=True)[["set", "layer", "head", "score", "mean", "lo", "hi", "n"]]
    return df, summ


# ============================================================================ launcher: tasks / run
BLOCK_KEYS = ("name", "kind", "models", "dtypes")


def _root(exp: str, model: str, rev: str, dtype: str, what: str) -> Path:
    return DATA / "results" / "attention" / exp / model / rev.replace(":", "_") / f"{dtype}-{what}"


def _size(model: str) -> float:
    from repetition.run_sweep import SIZE
    return next((v for k, v in SIZE.items() if f"-{k}" in model), 1.2)


def _tasks(exp: dict, kind: str) -> list[dict]:
    assert kind in ("attn_focus", "head_types"), kind
    defaults = FOCUS_DEFAULTS if kind == "attn_focus" else HEAD_DEFAULTS
    settings = {**defaults, **(exp.get("attention" if kind == "attn_focus" else "heads") or {})}
    out = []
    for block in exp["blocks"]:
        params = {**settings, **{k: v for k, v in block.items() if k not in BLOCK_KEYS}}
        for mkey, sel in block["models"].items():
            spec = load_spec(mkey)
            for rev in _revisions(spec, sel):
                for bd in block.get("dtypes", ["float32"]):
                    dtype = _dtype_for(spec, rev, bd)
                    t = dict(kind=kind, exp=exp["name"], block=block.get("name", kind), model=mkey, rev=rev,
                             step=spec.revision(rev).step, dtype=dtype,
                             pool=exp.get("pool", exp.get("behavior", {}).get("pool", "prompts/minipile_pool.parquet")),
                             params=params,
                             out=str(_root(exp["name"], mkey, rev, dtype, "focus" if kind == "attn_focus" else "heads")))
                    unit = (0.3 + _size(mkey)) * DT_COST[dtype] / 1e6
                    if kind == "attn_focus":
                        t["behavior"] = dict(exp.get("behavior", {}))
                        ntok = params["n_prompts"] * len(params["conds"]) * (64 + t["behavior"].get("len", 256))
                        t["cost"] = round(unit * 0.1 * ntok + 0.05, 3)     # forward + per-layer reductions
                    else:
                        ntok = params["n_rand"] * 2 * params["rand_len"] + params["n_nat"] * (64 + 64)
                        t["cost"] = round(unit * 0.05 * ntok + 0.05, 3)
                    out.append(t)
    dirs = [t["out"] for t in out]
    assert len(dirs) == len(set(dirs)), "two tasks would write the same directory"
    return out


def focus_tasks(exp: dict) -> list[dict]:
    """exp: name, behavior {exp, len, n, decoding, pool}, attention {FOCUS_DEFAULTS overrides},
    blocks [{name, models: {key: grid|list}, dtypes}]."""
    return _tasks(exp, "attn_focus")


def head_tasks(exp: dict) -> list[dict]:
    """exp: name, heads {HEAD_DEFAULTS overrides}, blocks [{name, models, dtypes}]."""
    return _tasks(exp, "head_types")


def _pool(task) -> pd.DataFrame:
    p = Path(task["pool"])
    return pd.read_parquet(p if p.is_absolute() else DATA / p,
                           columns=["prompt_id", "text32", "text64", "pool_rank"])


def run_focus(task: dict, model, tok, meta: dict, spec) -> dict:
    from repetition.ablate import _write, find_behavior_dir
    from repetition.attribution.positions import load_run, prompt_ids
    from repetition.core.io import mark_done
    t0 = time.time()
    p = {**FOCUS_DEFAULTS, **task.get("params", {})}
    run_dir = find_behavior_dir(task["behavior"], task["model"], task["rev"], task["dtype"])
    rows, bmeta = load_run(run_dir)
    ranks = sorted({(int(r["pool_rank"]), int(r["prompt_id"])) for r in rows})
    keep = {pid for _, pid in ranks[:int(p["n_prompts"])]}
    rows = [r for r in rows if int(r["prompt_id"]) in keep]
    pool = _pool(task)
    conds = list(p["conds"])
    prompts = prompt_ids(tok, pool[pool.prompt_id.isin(keep)], sorted(set(conds) | {"icl"}), spec.add_bos)
    nb = 1 if spec.add_bos and tok.bos_token_id is not None else 0
    icl_src = {pid: ids[nb:nb + (len(ids) - nb) // 2] for (pid, c), ids in prompts.items() if c == "icl"}
    items, skipped = focus_items(rows, prompts, eos_id=tok.eos_token_id, conds=conds, icl_src=icl_src)
    V = model.config.vocab_size
    base, lead = token_class_table(tok, V)
    set_eager(model)
    vals = run_focus_items(model, items, base, lead, tok.pad_token_id, int(p["batch_size"]), progress=True)
    df, pr = focus_tables(items, vals, base, lead)
    summ = summarize_focus(items, vals, base, lead, conds, int(p["n_boot"]), int(p["seed"]), float(p["alpha"]))
    lab = dict(model=task["model"], revision=task["rev"], step=task.get("step"), dtype=task["dtype"])
    out = Path(task["out"])
    _write(df.assign(**lab), out / "focus.parquet")
    _write(pr.assign(**lab), out / "prompts.parquet")
    _write(summ.assign(**lab), out / "summary.parquet")
    cls_counts = {c: int((base == i).sum()) for i, c in enumerate(CLASSES)}
    cls_counts["function_candidates"] = int((base == _FUNC_CAND).sum())
    info = dict(rows=len(df), items=len(items), skipped=len(skipped),
                skipped_reasons=pd.Series([s["reason"] for s in skipped]).value_counts().to_dict() if skipped else {},
                n_repeating={c: int(sum(it["rep"] for it in items if it["cond"] == c)) for c in conds},
                behavior_dir=str(run_dir), class_proxy="FUNCTION_WORDS list + tokenizer string classes (no spaCy)",
                vocab_classes=cls_counts, seconds=round(time.time() - t0, 1),
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        info["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    mark_done(out, task=task, **info, **meta)
    return info


def run_heads(task: dict, model, tok, meta: dict, spec) -> dict:
    from repetition.ablate import _write
    from repetition.core.io import mark_done
    t0 = time.time()
    p = {**HEAD_DEFAULTS, **task.get("params", {})}
    inputs = head_inputs(tok, _pool(task), model.config.vocab_size, spec.add_bos, p)
    set_eager(model)
    vals = run_head_seqs(model, [x[2] for x in inputs], [x[3] for x in inputs], tok.pad_token_id,
                         int(p["batch_size"]))
    df, summ = head_tables(inputs, vals, int(p["n_boot"]), int(p["seed"]), float(p["alpha"]))
    lab = dict(model=task["model"], revision=task["rev"], step=task.get("step"), dtype=task["dtype"])
    out = Path(task["out"])
    _write(df.assign(**lab), out / "heads_seq.parquet")
    _write(summ.assign(**lab), out / "heads.parquet")
    info = dict(rows=len(df), seqs={s: int(sum(x[0] == s for x in inputs)) for s in ("rand", "nat_raw64", "nat_icl")},
                seconds=round(time.time() - t0, 1),
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu")
    mark_done(out, task=task, **info, **meta)
    return info


def run(task: dict, loader=None) -> None:
    from repetition.core.io import is_done
    from repetition.core.load import load
    assert task["kind"] in ("attn_focus", "head_types"), task["kind"]
    if is_done(task["out"]):
        print(f"{task['kind']} skip (done) {task['model']}@{task['rev']}", flush=True)
        return
    spec = load_spec(task["model"])
    model, tok, meta = (loader or load)(spec, task["rev"], task["dtype"])
    assert next(model.parameters()).dtype == torch.float32 or task["dtype"] != "float32"
    try:
        info = (run_focus if task["kind"] == "attn_focus" else run_heads)(task, model, tok, meta, spec)
        print(f"  {task['kind']} {task['model']}@{task['rev']}: {info['rows']} rows, {info['seconds']}s", flush=True)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
