"""Head ablation: one head at a time (teacher-forced) and sets of heads (teacher-forced and in generation).

ablate   Every head of one (model, checkpoint). One forward pass holds B sequences x Mg masks; the first mask of every
         group removes nothing, so intact and ablated values come from the same batch. Read at the positions of
         repetition.attribution.positions (Natural k = 1-3, copying k = 1-3 copies in the context):
             delta = C(ablated) - C(intact),   C = logit[ctok] - logit[ntok]
         ctok = the token that continues the repetition, ntok = the strongest other token of the intact model, held
         fixed. delta < 0: the head supports repetition.
topk     The k heads that support one condition most (ranked by -delta on half A of the prompts, repetition.stats.split_ab)
         removed together, against random sets of the same size ('random{k}') and random sets with the same number of
         heads per layer ('random_lm{k}'). Text is generated from the prompts of half B, which the ranking never saw.
         With `ppl`, the loss on held-out documents is measured for every set.

Modes, applied to the input of the attention output projection, z = [.., H * head_dim]:
  zero        z_h <- 0
  mean        z_h <- mean of z_h over all tokens of separate reference prompts (pool ranks after the scored ones)
  freeze_rms  OLMo-2 only: the head's write is subtracted after the post-attention norm, whose scale stays that of the
              intact run (separates the head's effect from the renormalisation)
Sequences are cut after their last readout, and layers below the first ablated one are run once per batch.
Default batch sizes fit a 40 GB GPU for the 1B models in float32; set token_budget / max_rows in the experiment file.

Output (one directory per task, zstd parquet + _DONE.json):
  results/ablation/{exp}/{model}/{checkpoint}/{dtype}-{mode}/L{a}-{b}/ablate.parquet                 columns TF_COLUMNS
  results/ablation_sets/{exp}/{model}/{checkpoint}/{dtype}-{mode}/topk-{block}/{tf,gen,ppl}.parquet
Launch with repetition.run_analysis.
"""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch

from repetition.core.arch import ModelSpec, get_module, load_spec, resolve_arch
from repetition.run_sweep import DATA, DT_COST, SIZE, _dtype_for, _revisions

MODES = ("zero", "mean", "freeze_rms")
REGIONS = ("prompt2", "pre", "cycle", "cont")
TOKEN_BUDGET = {2: 131072, 4: 65536}     # rows x padded length per forward, by bytes per element (see docstring)
LM_CHUNK = 1 << 27                       # logits floats materialised at once (512 MB in fp32)
NULL_REL_TOL = 2e-4                      # null rows vs the unhooked clean pass (different batch shapes), float32
SPLIT_SEED = 42
TF_FACTOR = 0.05                         # teacher-forced token vs generated token, relative cost
TF_COLUMNS = ["level", "model", "revision", "step", "dtype", "mode", "set", "layer", "head", "n_ablated",
              "prompt_id", "split", "cond", "condition", "k", "region", "readout_id", "pos", "ctok", "ntok",
              "ntok_all", "stored_tok", "mismatch", "ld_clean", "ld_abl", "delta", "delta_all", "logp_clean",
              "d_logp", "margin_clean", "d_margin", "flip", "err_clean", "d_err", "n_pos"]
GEN_COLUMNS = ["model", "revision", "step", "dtype", "mode", "set", "rep", "k_set", "heads", "prompt_id",
               "pool_rank", "split", "cond", "repeats", "repeats_any", "period", "onset", "n_copies", "time", "event", "gen_len",
               "eos_pos"]


# ============================================================================ hooks
def _dims(model, spec):
    d = resolve_arch(model, spec)
    return d["n_layers"], d["n_heads"], d["head_dim"]


class HeadMasker:
    """Per-row head ablation on every layer's o_proj (forward_pre_hook; freeze_rms: + a forward hook on the
    post-attention norm). keep: bool [R, L, H] or [1, L, H] (broadcast, e.g. during generation); True = keep.
    Layers with nothing ablated are not touched (the hook returns None), so keep=None / all-True reproduces the
    unhooked model bit for bit. core.hooks.o_proj_prehook does the same for one head list and one row mask;
    this class vectorises different heads per row (tested equal to it)."""

    def __init__(self, model, spec: ModelSpec, mode: str = "zero", mean_z: Optional[torch.Tensor] = None):
        assert mode in MODES, mode
        self.model, self.spec, self.mode = model, spec, mode
        self.L, self.H, self.hd = _dims(model, spec)
        p = spec.paths
        self.o_proj = [get_module(model, p["o_proj"].format(i=l)) for l in range(self.L)]
        if mode == "freeze_rms":
            assert p["post_attn_norm"], f"freeze_rms needs a post-sublayer norm ({spec.family} has none)"
            self.post = [get_module(model, p["post_attn_norm"].format(i=l)) for l in range(self.L)]
        if mode == "mean":
            assert mean_z is not None and tuple(mean_z.shape) == (self.L, self.H * self.hd), "mean_z [L, H*hd]"
            self.mean_z = mean_z.float().to(self.o_proj[0].weight.device)
        self.keep: Optional[torch.Tensor] = None
        self.active = [False] * self.L
        self._z: dict = {}
        self._handles: list = []

    def set(self, keep: Optional[torch.Tensor]):
        if keep is not None:
            assert keep.dim() == 3 and keep.shape[1:] == (self.L, self.H), keep.shape
            keep = keep.to(self.o_proj[0].weight.device, torch.bool)
            self.active = [(~keep[:, l]).any().item() for l in range(self.L)]
        else:
            self.active = [False] * self.L
        self.keep = keep
        self._z = {}

    def _pre(self, l):
        def hook(module, args):
            if not self.active[l]:
                return None
            x = args[0]
            k = self.keep[:, l]                                           # [R|1, H]
            assert k.shape[0] in (1, x.shape[0]), f"keep rows {k.shape[0]} vs batch {x.shape[0]}"
            if self.mode == "freeze_rms":
                self._z[l] = x
                return None
            xv = x.reshape(*x.shape[:-1], self.H, self.hd)
            kk = k.reshape(k.shape[0], *([1] * (x.dim() - 2)), self.H, 1)
            if self.mode == "zero":
                fill = torch.zeros((), dtype=x.dtype, device=x.device)
            else:
                fill = self.mean_z[l].reshape(self.H, self.hd).to(x.dtype)
            return (torch.where(kk, xv, fill).reshape(x.shape), *args[1:])
        return hook

    def _post(self, l):
        W = self.o_proj[l].weight                                         # [d, H*hd]
        nm = self.post[l] if self.mode == "freeze_rms" else None

        def hook(module, args, out):
            if not self.active[l]:
                return None
            z, o = self._z.pop(l), args[0]
            k = self.keep[:, l]
            kk = k.reshape(k.shape[0], *([1] * (z.dim() - 2)), self.H, 1)
            za = torch.where(kk, 0.0, z.reshape(*z.shape[:-1], self.H, self.hd).float())   # ablated heads only
            c = za.reshape(z.shape).float() @ W.float().T                                  # Sum_ablated c_h
            scale = nm.weight.float() * torch.rsqrt(o.float().pow(2).mean(-1, keepdim=True) + nm.variance_epsilon)
            return (out.float() - scale * c).to(out.dtype)
        return hook

    def __enter__(self):
        for l in range(self.L):
            self._handles.append(self.o_proj[l].register_forward_pre_hook(self._pre(l)))
            if self.mode == "freeze_rms":
                self._handles.append(self.post[l].register_forward_hook(self._post(l)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles, self.keep, self.active, self._z = [], None, [False] * self.L, {}


def keep_from_heads(heads, n_layers: int, n_heads: int) -> torch.Tensor:
    k = torch.ones(n_layers, n_heads, dtype=torch.bool)
    for l, h in heads:
        k[int(l), int(h)] = False
    return k


@contextmanager
def _layers_from(model, spec: ModelSpec, l0: int):
    """Temporarily make the base model run layers[l0:] only (input = inputs_embeds = cached residual)."""
    if l0 == 0:
        yield
        return
    path = spec.paths["layers"]
    parent = get_module(model, path.rsplit(".", 1)[0]) if "." in path else model
    attr = path.rsplit(".", 1)[-1]
    full = getattr(parent, attr)
    setattr(parent, attr, torch.nn.ModuleList(list(full)[l0:]))
    try:
        yield
    finally:
        setattr(parent, attr, full)


def _layer_list(model, spec):
    return get_module(model, spec.paths["layers"])


# ============================================================================ inputs
@dataclass
class Mask:
    label: str
    heads: tuple                 # ((layer, head), ...); () = null
    meta: dict = field(default_factory=dict)


def single_head_masks(layers: Sequence[int], n_heads: int) -> list[Mask]:
    return [Mask(f"L{l}H{h}", ((l, h),)) for l in layers for h in range(n_heads)]


@dataclass
class TFInputs:
    seqs: list                   # list[list[int]]
    readouts: pd.DataFrame       # positions.Readouts.table (+ split)
    regions: pd.DataFrame        # seq_idx, prompt_id, cond, prompt_len, n_bos, onset, period, repeats, gen_len, split
    skipped: pd.DataFrame        # prompt_id, cond, condition, k, reason


def build_tf_inputs(rows: list[dict], prompts: dict, *, eos_id, bos: Sequence[int] = (), vocab_size=None,
                    conditions=("natural", "icl", "cycle_icl", "nocycle", "null"), natural_conds=("raw32", "raw64"),
                    region_conds=("raw64", "icl"), ks=(0, 1, 2, 3), icl_ks=(1, 2, 3), seed: int = 0,
                    counts=None) -> TFInputs:
    """Readouts from the foundation (positions.build_readouts, unchanged) plus region sequences = stored prompt +
    generation (cut at EOS) for rows of `region_conds`. Identical sequences are shared."""
    from repetition.attribution.positions import build_readouts
    from repetition.core.detect import cut_at_eos, describe_loop, paper_repeats
    from repetition.stats import split_ab
    ro = build_readouts(rows, prompts, eos_id=eos_id, bos=bos, vocab_size=vocab_size, ks=ks, icl_ks=icl_ks,
                        natural_conds=natural_conds, conditions=conditions, seed=seed, counts=counts)
    seqs = list(ro.seqs)
    index = {tuple(s): i for i, s in enumerate(seqs)}
    reg, skipped = [], [ro.skipped]
    for r in rows:
        cond, pid = r["cond"], int(r["prompt_id"])
        if cond not in region_conds:
            continue
        prompt = prompts.get((pid, cond))
        why = None
        if prompt is None:
            why = "prompt_not_rebuilt"
        elif r.get("prompt_len") is not None and len(prompt) != r["prompt_len"]:
            why = f"prompt_len {len(prompt)} != stored {r['prompt_len']}"
        if why:
            skipped.append(pd.DataFrame([dict(prompt_id=pid, cond=cond, condition="region", k=-1, reason=why)]))
            continue
        gen, _ = cut_at_eos(r["gen"], eos_id)
        if not gen:
            skipped.append(pd.DataFrame([dict(prompt_id=pid, cond=cond, condition="region", k=-1,
                                              reason="empty_generation")]))
            continue
        s = list(prompt) + list(gen)
        if tuple(s) not in index:
            index[tuple(s)] = len(seqs)
            seqs.append(s)
        period, onset, _, _ = describe_loop(gen)
        reg.append(dict(seq_idx=index[tuple(s)], prompt_id=pid, cond=cond, prompt_len=len(prompt), n_bos=len(bos),
                        onset=onset, period=period, repeats=bool(paper_repeats(gen)) and period > 0,
                        gen_len=len(gen)))
    regions = pd.DataFrame(reg, columns=["seq_idx", "prompt_id", "cond", "prompt_len", "n_bos", "onset", "period",
                                         "repeats", "gen_len"])
    table = ro.table.copy()
    table["split"] = split_ab(table.prompt_id.to_numpy(), SPLIT_SEED) if len(table) else []
    regions["split"] = split_ab(regions.prompt_id.to_numpy(), SPLIT_SEED) if len(regions) else []
    sk = pd.concat([s for s in skipped if len(s)], ignore_index=True) if any(len(s) for s in skipped) else ro.skipped
    return TFInputs(seqs, table, regions, sk)


def region_masks(n_targets: int, prompt_len: int, n_bos: int, onset: int, period: int, repeats: bool) -> np.ndarray:
    """[4, n_targets] bool over input positions j = 0..n_targets-1 predicting target index t = j + 1 (onset and period from
    core.detect.describe_loop):
      prompt2  nb + h + 1 <= t < P, h = (P - nb) // 2 (icl: the copied half minus its first token)
      pre      P <= t < P + onset (repeating rows); every generated target otherwise
      cycle    t >= P + onset + period (repeating rows only: copyable from the previous cycle)
      cont     t >= P"""
    t = np.arange(1, n_targets + 1)
    P = prompt_len
    h = (P - n_bos) // 2
    m = np.zeros((4, n_targets), bool)
    m[0] = (t >= n_bos + h + 1) & (t < P)
    m[3] = t >= P
    if repeats:
        m[1] = (t >= P) & (t < P + onset)
        m[2] = t >= P + onset + period
    else:
        m[1] = t >= P
    return m


# ============================================================================ teacher-forced engine
def default_token_budget(dtype: torch.dtype) -> int:
    return TOKEN_BUDGET[4 if dtype == torch.float32 else 2]


def _excl_argmax(x: torch.Tensor, excl: list) -> torch.Tensor:
    x = x.clone()
    for i, e in enumerate(excl):
        if e:
            x[i, list(e)] = float("-inf")
    return x.argmax(-1)


def _best_other(top_v, top_i, tok):
    """Largest logit among v != tok, from the top-2 (values/indices [..., 2]); tok broadcastable to [...]."""
    return torch.where(top_i[..., 0] == tok, top_v[..., 1], top_v[..., 0])


@torch.no_grad()
def teacher_forced(model, spec: ModelSpec, tok, inputs: TFInputs, masks: list[Mask], *, mode: str = "zero",
                   mean_z: Optional[torch.Tensor] = None, token_budget: Optional[int] = None,
                   max_rows: Optional[int] = None, resume: bool = True, check: bool = True,
                   lm_chunk: int = LM_CHUNK, padding_side: str = "left", progress: bool = False):
    """Ablate every mask (one row each, plus a null row per group) on every sequence; returns (df, info).
    df: TF_COLUMNS minus the run-level ones (model, revision, step, dtype, mode are added by the caller), plus
    the masks' meta keys. info: null_err (max |null-row logits - unhooked clean logits| at the readouts),
    n_forward, tf_rows (rows run through the model), peak_mem_gb, tf_seconds."""
    L, H, hd = _dims(model, spec)
    p0 = next(model.parameters())
    dev, dtype = p0.device, p0.dtype
    token_budget = token_budget or default_token_budget(dtype)
    unembed = get_module(model, spec.paths["unembed"])
    V = unembed.weight.shape[0]
    seqs, ro, reg = inputs.seqs, inputs.readouts.reset_index(drop=True), inputs.regions
    masks = [m for m in masks if m.heads]
    assert masks, "no masks"
    for m in masks:
        for l, h in m.heads:
            assert 0 <= l < L and 0 <= h < H, (m.label, l, h)

    need: dict = {}
    ro_by_seq = {int(s): idx for s, idx in ro.groupby("seq_idx").indices.items()} if len(ro) else {}
    for s, idx in ro_by_seq.items():
        need[s] = int(ro.pos.to_numpy()[idx].max()) + 1                 # truncate after the last readout
    reg_by_seq = {int(r.seq_idx): r for r in reg.itertuples()}
    for s in reg_by_seq:
        need[s] = max(need.get(s, 0), len(seqs[s]) - 1)
    sidx = sorted(need)
    lengths = [need[s] for s in sidx]
    if not sidx:
        return pd.DataFrame(columns=TF_COLUMNS), dict(null_err=0.0, n_forward=0, tf_rows=0)
    T_max = max(lengths)
    rows_cap = max(2, min(max_rows or 10 ** 9, token_budget // T_max))
    g = max(1, rows_cap - 1)
    groups = [masks[i:i + g] for i in range(0, len(masks), g)]
    Mg_max = 1 + len(groups[0])
    keeps = [torch.stack([torch.ones(L, H, dtype=torch.bool)] + [keep_from_heads(m.heads, L, H) for m in grp])
             for grp in groups]
    l0s = [min(l for m in grp for l, _ in m.heads) if resume else 0 for grp in groups]
    from repetition.core.generate import batches_by_length
    from repetition.attribution.capture import pad_batch
    batches = batches_by_length(lengths, max(1, (max_rows or 10 ** 9) // Mg_max), 0, max(1, token_budget // Mg_max))
    layers = _layer_list(model, spec)
    meta_keys = sorted({k for m in masks for k in m.meta})
    out_ro, out_reg = [], []
    info = dict(null_err=0.0, n_forward=0, tf_rows=0)
    ro_pos = ro.pos.to_numpy() if len(ro) else np.zeros(0, int)
    ro_ctok = ro.ctok.to_numpy() if len(ro) else np.zeros(0, int)
    ro_excl = ro.excl_tok.to_numpy() if "excl_tok" in ro.columns else ro_ctok
    ro_cyc = ro.cycle_toks.tolist() if "cycle_toks" in ro.columns else [[]] * len(ro)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with HeadMasker(model, spec, mode, mean_z) as hm:
        for bi, bidx in enumerate(batches):
            bseq = [sidx[j] for j in bidx]
            ids, am, pos, offs = pad_batch([seqs[s][:need[s]] for s in bseq], tok.pad_token_id, padding_side, dev)
            B, T = ids.shape
            # ---- clean pass (unhooked): residual at the input of every l0, clean logits for the null check
            cache: dict = {}
            hs = []
            for l in sorted(set(l0s)):
                def cap(mod, args, kwargs, l=l):
                    cache[l] = args[0] if args else kwargs["hidden_states"]
                hs.append(layers[l].register_forward_pre_hook(cap, with_kwargs=True))
            try:
                hm.set(None)
                clean = model.base_model(input_ids=ids, attention_mask=am, position_ids=pos,
                                         use_cache=False).last_hidden_state
            finally:
                for h_ in hs:
                    h_.remove()
            info["n_forward"] += 1
            # readouts of this batch: unique (row, col)
            r_list, r_b, r_col = [], [], []
            for bj, s in enumerate(bseq):
                for ri in ro_by_seq.get(s, []):
                    r_list.append(ri)
                    r_b.append(bj)
                    r_col.append(offs[bj] + int(ro_pos[ri]))
            uniq = sorted(set(zip(r_b, r_col)))
            u_of = {u: i for i, u in enumerate(uniq)}
            r_u = np.array([u_of[(b, c)] for b, c in zip(r_b, r_col)], dtype=np.int64)
            for gi, grp in enumerate(groups):
                Mg = 1 + len(grp)
                l0 = l0s[gi]
                hm.set(keeps[gi].repeat(B, 1, 1))
                h0 = cache[l0].repeat_interleave(Mg, 0)
                try:
                    with _layers_from(model, spec, l0):
                        hid = model.base_model(inputs_embeds=h0, attention_mask=am.repeat_interleave(Mg, 0),
                                               position_ids=pos.repeat_interleave(Mg, 0),
                                               use_cache=False).last_hidden_state
                finally:
                    hm.set(None)
                del h0
                info["n_forward"] += 1
                info["tf_rows"] += B * Mg
                hid = hid.view(B, Mg, T, -1)
                if uniq:
                    out_ro.append(_readout_block(hid, clean, unembed, uniq, r_list, r_u, ro, ro_ctok, ro_excl,
                                                 ro_cyc, seqs, grp, meta_keys, lm_chunk, info, V))
                for bj, s in enumerate(bseq):
                    if s in reg_by_seq:
                        out_reg.append(_region_block(hid[bj], offs[bj], seqs[s], reg_by_seq[s], unembed, grp,
                                                     meta_keys, lm_chunk, V))
                del hid
            if progress:
                print(f"  tf batch {bi + 1}/{len(batches)} ({time.time() - t0:.0f}s)", flush=True)
    if check and dtype == torch.float32 and out_ro:
        assert info["null_err"] <= info["null_tol"], \
            f"{spec.key}: null rows differ from the unhooked clean pass: {info['null_err']} > {info['null_tol']}"
    if torch.cuda.is_available():
        info["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    info["tf_seconds"] = round(time.time() - t0, 1)
    df = pd.concat(out_ro + out_reg, ignore_index=True) if (out_ro or out_reg) else pd.DataFrame(columns=TF_COLUMNS)
    return df, info


def _mask_cols(grp: list[Mask], meta_keys) -> dict:
    single = [len(m.heads) == 1 for m in grp]
    d = dict(set=np.array([m.label for m in grp], dtype=object),
             layer=np.array([m.heads[0][0] if s else -1 for m, s in zip(grp, single)], np.int16),
             head=np.array([m.heads[0][1] if s else -1 for m, s in zip(grp, single)], np.int16),
             n_ablated=np.array([len(m.heads) for m in grp], np.int16))
    for k in meta_keys:
        d[k] = np.array([m.meta.get(k) for m in grp], dtype=object)
    return d


def _readout_block(hid, clean, unembed, uniq, r_list, r_u, ro, ro_ctok, ro_excl, ro_cyc, seqs, grp, meta_keys,
                   lm_chunk, info, V):
    B, Mg, T, d = hid.shape
    nU = len(uniq)
    ub = torch.tensor([u[0] for u in uniq], device=hid.device)
    uc = torch.tensor([u[1] for u in uniq], device=hid.device)
    step = max(1, lm_chunk // (Mg * V))
    R = len(r_list)
    res = {k: np.zeros((R, Mg), np.float32) for k in ("lc", "ln", "lna", "lse", "bo")}
    top1 = np.zeros((R, Mg), np.int64)
    ntok = np.zeros(R, np.int64)
    ntok_all = np.zeros(R, np.int64)
    r_list_a = np.asarray(r_list)
    for a in range(0, nU, step):
        b = min(nU, a + step)
        X = hid[ub[a:b], :, uc[a:b]]                                   # [u, Mg, d]
        lg = unembed(X).float()                                        # [u, Mg, V]
        ref = unembed(clean[ub[a:b], uc[a:b]]).float()                 # [u, V]
        err = float((lg[:, 0] - ref).abs().max())
        info["null_err"] = max(info["null_err"], err)
        info["null_tol"] = max(info.get("null_tol", 0.0), NULL_REL_TOL * max(1.0, float(ref.abs().max())))
        lse = torch.logsumexp(lg, -1)
        tv, ti = lg.topk(2, -1)
        sel = np.flatnonzero((r_u >= a) & (r_u < b))
        if not len(sel):
            continue
        ui = torch.as_tensor(r_u[sel] - a, device=lg.device)
        rid = r_list_a[sel]
        ct = torch.as_tensor(ro_ctok[rid].astype(np.int64), device=lg.device)
        ex = [[int(ro_ctok[r]), int(ro_excl[r])] for r in rid]
        null = lg[ui, 0]                                               # [p, V]
        nt = _excl_argmax(null, ex)
        nta = _excl_argmax(null, [e + list(ro_cyc[r] if ro_cyc[r] is not None else []) for e, r in zip(ex, rid)])
        ar = torch.arange(Mg, device=lg.device)
        g_ = lambda t: lg[ui[:, None], ar[None, :], t[:, None]]        # [p, Mg]
        res["lc"][sel] = g_(ct).cpu().numpy()
        res["ln"][sel] = g_(nt).cpu().numpy()
        res["lna"][sel] = g_(nta).cpu().numpy()
        res["lse"][sel] = lse[ui].cpu().numpy()
        res["bo"][sel] = _best_other(tv[ui], ti[ui], ct[:, None]).cpu().numpy()
        top1[sel] = ti[ui][..., 0].cpu().numpy()
        ntok[sel] = nt.cpu().numpy()
        ntok_all[sel] = nta.cpu().numpy()
        del lg, ref
    ld = res["lc"] - res["ln"]
    ld_all = res["lc"] - res["lna"]
    logp = res["lc"] - res["lse"]
    margin = res["lc"] - res["bo"]
    sub = ro.iloc[r_list_a]
    stored = np.array([seqs[s][p + 1] for s, p in zip(sub.seq_idx, sub.pos)], np.int64)
    n = Mg - 1
    rep = lambda x: np.repeat(np.asarray(x), n)
    out = dict(level="readout", prompt_id=rep(sub.prompt_id), split=rep(sub.split), cond=rep(sub.cond),
               condition=rep(sub.condition), k=rep(sub.k).astype(np.int16), region="",
               readout_id=rep(sub.readout_id), pos=rep(sub.pos), ctok=rep(sub.ctok), ntok=rep(ntok),
               ntok_all=rep(ntok_all), stored_tok=rep(stored), mismatch=rep(top1[:, 0] != stored),
               ld_clean=rep(ld[:, 0]), ld_abl=ld[:, 1:].ravel(), delta=(ld[:, 1:] - ld[:, :1]).ravel(),
               delta_all=(ld_all[:, 1:] - ld_all[:, :1]).ravel(), logp_clean=rep(logp[:, 0]),
               d_logp=(logp[:, 1:] - logp[:, :1]).ravel(), margin_clean=rep(margin[:, 0]),
               d_margin=(margin[:, 1:] - margin[:, :1]).ravel(),
               flip=(top1[:, 1:] != top1[:, :1]).ravel().astype(np.float32),
               err_clean=rep((top1[:, 0] != sub.ctok.to_numpy()).astype(np.float32)),
               d_err=((top1[:, 1:] != sub.ctok.to_numpy()[:, None]).astype(np.float32)
                      - (top1[:, :1] != sub.ctok.to_numpy()[:, None])).ravel(),
               n_pos=np.int32(1))
    for k, v in _mask_cols(grp, meta_keys).items():
        out[k] = np.tile(v, R)
    return pd.DataFrame(out)


def _region_block(h, off, seq, r, unembed, grp, meta_keys, lm_chunk, V):
    """h [Mg, T, d] of one sequence; positions off .. off+n-1 predict seq[1..n]."""
    Mg = h.shape[0]
    n = len(seq) - 1
    tgt = torch.tensor(seq[1:n + 1], device=h.device)
    lp, mg, t1 = (np.zeros((Mg, n), np.float32), np.zeros((Mg, n), np.float32), np.zeros((Mg, n), np.int64))
    step = max(1, lm_chunk // (n * V))
    for a in range(0, Mg, step):
        b = min(Mg, a + step)
        lg = unembed(h[a:b, off:off + n]).float()                      # [m, n, V]
        tl = lg.gather(-1, tgt.expand(b - a, n)[..., None])[..., 0]
        tv, ti = lg.topk(2, -1)
        lp[a:b] = (tl - torch.logsumexp(lg, -1)).cpu().numpy()
        mg[a:b] = (tl - _best_other(tv, ti, tgt[None])).cpu().numpy()
        t1[a:b] = ti[..., 0].cpu().numpy()
        del lg
    masks = region_masks(n, r.prompt_len, r.n_bos, r.onset, r.period, bool(r.repeats))   # [4, n]
    err = (t1 != tgt.cpu().numpy()[None]).astype(np.float32)
    flip = (t1[1:] != t1[:1]).astype(np.float32)
    npos = masks.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = lambda x: (x @ masks.T.astype(np.float32)) / npos      # [m, n] -> [m, 4]
        d_lp, d_mg, d_er, fl = mean(lp[1:] - lp[:1]), mean(mg[1:] - mg[:1]), mean(err[1:] - err[:1]), mean(flip)
        c_lp, c_mg, c_er = mean(lp[:1])[0], mean(mg[:1])[0], mean(err[:1])[0]
    keep = npos > 0
    regs = np.array(REGIONS)[keep]
    m = Mg - 1
    nr = len(regs)
    out = dict(level="region", prompt_id=r.prompt_id, split=r.split, cond=r.cond, condition="region",
               k=np.int16(-1), region=np.tile(regs, m), readout_id=-1, pos=-1, ctok=-1, ntok=-1, ntok_all=-1,
               stored_tok=-1, mismatch=False, ld_clean=np.nan, ld_abl=np.nan, delta=np.nan, delta_all=np.nan,
               logp_clean=np.tile(c_lp[keep], m), d_logp=d_lp[:, keep].ravel(),
               margin_clean=np.tile(c_mg[keep], m), d_margin=d_mg[:, keep].ravel(), flip=fl[:, keep].ravel(),
               err_clean=np.tile(c_er[keep], m), d_err=d_er[:, keep].ravel(), n_pos=np.tile(npos[keep], m))
    for k, v in _mask_cols(grp, meta_keys).items():
        out[k] = np.repeat(v, nr)
    return pd.DataFrame(out)


# ============================================================================ mean reference, generation
@torch.no_grad()
def compute_mean_z(model, spec: ModelSpec, tok, seqs: list[list[int]], batch_size: int = 16) -> torch.Tensor:
    """Mean o_proj input [L, H*hd] (float32) over all non-pad positions of `seqs` (core.hooks.capture_z)."""
    from repetition.attribution.capture import pad_batch
    from repetition.core.hooks import capture_z
    L, H, hd = _dims(model, spec)
    dev = next(model.parameters()).device
    tot = torch.zeros(L, H * hd, dtype=torch.float64, device=dev)
    n = 0
    for a in range(0, len(seqs), batch_size):
        ids, am, pos, _ = pad_batch(seqs[a:a + batch_size], tok.pad_token_id, "left", dev)
        with capture_z(model, spec, list(range(L))) as z:
            model.base_model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False)
        m = am.bool()
        for l in range(L):
            tot[l] += z[l][m].double().sum(0)
        n += int(m.sum())
    return (tot / max(n, 1)).float()


def generate_ablated(model, spec: ModelSpec, tok, prompts: list[list[int]], heads, *, mode: str = "zero",
                     mean_z=None, max_new_tokens: int = 256, batch_size: int = 64, token_budget=None,
                     decoding=None) -> list[dict]:
    """Greedy (default) generation with `heads` ablated in every row (core.generate.generate); one dict per prompt
    in input order: gen, eos_pos, repeats, period, onset, n_copies, time (censored at max_new_tokens), event."""
    from repetition.core.detect import detect
    from repetition.core.generate import Decoding, generate
    L, H, _ = _dims(model, spec)
    out: list = [None] * len(prompts)
    with HeadMasker(model, spec, mode, mean_z) as hm:
        hm.set(keep_from_heads(heads, L, H)[None] if heads else None)
        for i, g in generate(model, tok, prompts, max_new_tokens, decoding or Decoding(), batch_size, token_budget):
            lp = detect(g["gen"])
            out[i] = dict(gen=g["gen"], eos_pos=g["eos_pos"], gen_len=len(g["gen"]), repeats=bool(lp.repeats),
                          cycle=lp.cycle,
                          period=lp.period, onset=lp.onset, n_copies=lp.n_copies,
                          time=lp.onset if lp.repeats else max_new_tokens, event=int(lp.repeats))
    return out


def loop_is_prompt(cycle, prompt) -> bool:
    """Same rule as repetition.collect.loop_is_prompt."""
    from repetition.collect import loop_is_prompt as f
    return f(cycle, prompt)


# ============================================================================ head scores / sets
def head_scores(df: pd.DataFrame, condition: str = "natural", ks=(1, 2, 3), split: Optional[str] = "A",
                value: str = "delta") -> pd.DataFrame:
    """Per-head score = - mean over prompts (prompt-level means first) of `value` at single-head readouts of
    `condition` (k in ks) on `split` (None = all). Positive = ablating the head lowers LD (it supports ctok)."""
    d = df[(df.level == "readout") & (df.n_ablated == 1) & (df.condition == condition)]
    if ks is not None:
        d = d[d.k.isin(list(ks))]
    if split is not None:
        d = d[d.split == split]
    pp = d.groupby(["layer", "head", "prompt_id"])[value].mean()
    s = (-pp.groupby(level=[0, 1]).mean()).rename("score").reset_index()
    return s.sort_values(["score", "layer", "head"], ascending=[False, True, True], kind="mergesort") \
        .reset_index(drop=True)


def topk_sets(scores: pd.DataFrame, ks: Sequence[int], n_random: int = 5, seed: int = 0,
             all_heads: Optional[list] = None, n_random_lm: int = 0) -> list[Mask]:
    """Top-k heads by `score` (descending) and n_random size-matched random sets drawn uniformly from all heads
    (seed, k, rep) -> reproducible. meta: rep, k_set, heads (json).
    n_random_lm > 0 adds, per k, layer-matched random sets 'random_lm{k}' (layer_matched_heads: same per-layer
    head counts as top-k, other heads of those layers); the order of the other sets is unchanged."""
    ranked = list(zip(scores.layer.astype(int), scores["head"].astype(int)))
    pool = all_heads or ranked
    out = []
    for k in ks:
        top = tuple(sorted(ranked[:k]))
        out.append(Mask(f"top{k}", top, dict(rep=0, k_set=k, heads=json.dumps([list(x) for x in top]))))
        for r in range(n_random):
            rng = np.random.default_rng([seed, k, r])
            pick = tuple(sorted(pool[i] for i in rng.choice(len(pool), size=k, replace=False)))
            out.append(Mask(f"random{k}", pick, dict(rep=r, k_set=k, heads=json.dumps([list(x) for x in pick]))))
        for r in range(n_random_lm):
            pick = layer_matched_heads(top, pool, np.random.default_rng([seed, k, r, LM_STREAM]))
            out.append(Mask(f"random_lm{k}", pick, dict(rep=r, k_set=k, heads=json.dumps([list(x) for x in pick]))))
    return out


LM_STREAM = 7          # extra seed word of the layer-matched draws (uniform draws use [seed, k, rep])


def layer_matched_heads(target, all_heads: Sequence, rng: np.random.Generator) -> tuple:
    """Random head set with the per-layer histogram of `target`: for every layer l holding c_l target heads, c_l
    heads of layer l drawn uniformly without replacement from the layer's NON-target heads (all_heads restricted
    to l). If a layer has fewer than c_l non-target heads, all of them are taken and the rest is drawn from the
    layer's target heads (overlap only where unavoidable, e.g. large k). Returns sorted ((layer, head), ...)."""
    tgt = {(int(l), int(h)) for l, h in target}
    by_layer: dict = {}
    for l, h in all_heads:
        by_layer.setdefault(int(l), []).append((int(l), int(h)))
    pick = []
    for l in sorted({l for l, _ in tgt}):
        c = sum(1 for x in tgt if x[0] == l)
        heads = sorted(by_layer.get(l, []))
        assert len(heads) >= c, f"layer {l}: {c} target heads but only {len(heads)} heads"
        other = [x for x in heads if x not in tgt]
        mine = [x for x in heads if x in tgt]
        if len(other) >= c:
            pick += [other[i] for i in rng.choice(len(other), size=c, replace=False)]
        else:
            pick += other + [mine[i] for i in rng.choice(len(mine), size=c - len(other), replace=False)]
    return tuple(sorted(pick))


# ============================================================================ held-out loss
HELDOUT = "prompts/minipile_heldout.parquet"
PPL_DEFAULTS = dict(sources=["test512", "pool64"], n_test=200, test_len=512, min_chars=3000, max_chars=8000,
                    pool_offset=5000, n_pool=500, early=64, batch_size=16)


def build_heldout(out: Optional[Path] = None, n: int = 400, min_chars: int = 3000, max_chars: int = 8000) -> pd.DataFrame:
    """The first n documents of the MiniPile test split with >= min_chars characters, cut to max_chars. Prompts come from
    the train split, so none of these texts is ever a prompt."""
    from datasets import load_dataset
    texts = load_dataset("JeanKaddour/minipile", split="test")["text"]
    rows = [dict(doc_id=i, text=t[:max_chars]) for i, t in enumerate(texts) if isinstance(t, str) and len(t) >= min_chars]
    df = pd.DataFrame(rows[:n])
    assert len(df) == n, f"only {len(df)} test documents with >= {min_chars} chars"
    _write(df, Path(out) if out else DATA / HELDOUT)
    return df


def heldout_seqs(task, spec, tok) -> tuple[dict, dict]:
    """{source: [token lists]} for the perplexity eval (params.ppl, defaults PPL_DEFAULTS) and an info dict.
    test512: the first n_test held-out test documents (HELDOUT, built by build_heldout) with >= test_len tokens
             under this model's tokenizer, truncated to test_len tokens (BOS prepended for add_bos models).
    pool64:  raw64 prompts of pool ranks [pool_offset, pool_offset + n_pool): same distribution as the prompts,
             but ranks no experiment uses (behaviour runs use ranks < 2000, the mean reference < 1500)."""
    from repetition.core.prompts import condition_ids
    given = task["params"].get("ppl")
    pp = dict(PPL_DEFAULTS, **(given if isinstance(given, dict) else {}))
    bos = _bos(tok, spec)
    out, info = {}, {}
    if "test512" in pp["sources"]:
        path = DATA / HELDOUT
        docs = pd.read_parquet(path) if path.exists() else build_heldout(path)
        L = int(pp["test_len"])
        seqs, ids = [], []
        for did, text in zip(docs.doc_id, docs.text):
            t = tok(text, add_special_tokens=False)["input_ids"]
            if len(t) + len(bos) >= L:
                seqs.append((bos + list(t))[:L])
                ids.append(int(did))
            if len(seqs) >= int(pp["n_test"]):
                break
        assert seqs, "no held-out document is long enough"
        out["test512"] = seqs
        info["ppl_test_doc_ids"] = ids
    if "pool64" in pp["sources"]:
        off, n = int(pp["pool_offset"]), int(pp["n_pool"])
        n_beh = int(task["behavior"].get("n", 1000))
        assert off >= max(2000, n_beh + int(task["params"].get("n_ref", 500))), "pool64 overlaps used prompt ranks"
        pool_path = Path(task["pool"])
        pool = pd.read_parquet(pool_path if pool_path.is_absolute() else DATA / pool_path).sort_values("pool_rank")
        pool = pool.iloc[off:off + n]
        assert len(pool) == n, f"pool too small for ranks [{off}, {off + n})"
        out["pool64"] = condition_ids(tok, pool, "raw64", spec.add_bos)
        info["ppl_pool_ranks"] = [off, off + n]
    info["ppl_params"] = pp
    return out, info


@torch.no_grad()
def heldout_nll(model, spec: ModelSpec, tok, sources: dict, sets: list[Mask], *, mode: str = "zero",
                mean_z=None, early: int = 64, batch_size: int = 16, token_budget: Optional[int] = None,
                lm_chunk: int = LM_CHUNK) -> pd.DataFrame:
    """Teacher-forced next-token NLL of every document of every source with each set ablated (all rows of a batch
    share the set; the 'none' set, if given, is the clean model). One row per (set, source, doc): nll_sum and
    n_tok over all predicted tokens (targets 1..n-1, BOS never a target), nll_early / n_early over targets at
    positions < early (short-context part), so mean NLL = nll_sum / n_tok."""
    from repetition.attribution.capture import pad_batch
    from repetition.core.generate import batches_by_length
    L, H, _ = _dims(model, spec)
    dev = next(model.parameters()).device
    unembed = get_module(model, spec.paths["unembed"])
    V = unembed.weight.shape[0]
    token_budget = token_budget or default_token_budget(next(model.parameters()).dtype) // 2
    frames = []
    with HeadMasker(model, spec, mode, mean_z) as hm:
        for s in sets:
            hm.set(keep_from_heads(s.heads, L, H)[None] if s.heads else None)
            for src, seqs in sources.items():
                nll = np.zeros(len(seqs), np.float64)
                nll_e = np.zeros(len(seqs), np.float64)
                for idx in batches_by_length([len(x) for x in seqs], batch_size, 0, token_budget):
                    ids, am, pos, offs = pad_batch([seqs[i] for i in idx], tok.pad_token_id, "right", dev)
                    hid = model.base_model(input_ids=ids, attention_mask=am, position_ids=pos,
                                           use_cache=False).last_hidden_state
                    B, T = ids.shape
                    step = max(1, lm_chunk // (T * V))
                    for a in range(0, B, step):
                        b = min(B, a + step)
                        lp = torch.log_softmax(unembed(hid[a:b, :-1]).float(), -1)
                        tl = -lp.gather(-1, ids[a:b, 1:, None])[..., 0]            # [m, T-1]
                        m = am[a:b, 1:].bool()
                        tpos = torch.arange(1, T, device=dev)[None]
                        nll[[idx[j] for j in range(a, b)]] = (tl * m).sum(1).double().cpu().numpy()
                        nll_e[[idx[j] for j in range(a, b)]] = (tl * (m & (tpos < early))).sum(1).double().cpu().numpy()
                        del lp, tl
                    del hid
                n_tok = np.array([len(x) - 1 for x in seqs], np.int32)
                n_bos = np.array([1 if (spec.add_bos and tok.bos_token_id is not None and x and
                                        x[0] == tok.bos_token_id) else 0 for x in seqs], np.int32)
                n_early = np.minimum(n_tok, early - 1).astype(np.int32)
                frames.append(pd.DataFrame(dict(set=s.label, rep=s.meta.get("rep", 0),
                                                k_set=s.meta.get("k_set", len(s.heads)),
                                                heads=s.meta.get("heads", json.dumps([list(x) for x in s.heads])),
                                                source=src, doc=np.arange(len(seqs)), n_tok=n_tok, n_bos=n_bos,
                                                nll_sum=nll, n_early=n_early, nll_early=nll_e)))
    return pd.concat(frames, ignore_index=True)


PPL_COLUMNS = ["model", "revision", "step", "dtype", "mode", "set", "rep", "k_set", "heads", "source", "doc",
               "n_tok", "n_bos", "nll_sum", "n_early", "nll_early"]


def _run_ppl(task, spec, model, tok, sets: list[Mask], mean_z) -> tuple[Optional[pd.DataFrame], dict]:
    """params.ppl given -> ppl.parquet rows for the 'none' set + every ablated set (PPL_COLUMNS), else None."""
    if not task["params"].get("ppl"):
        return None, {}
    t1 = time.time()
    sources, info = heldout_seqs(task, spec, tok)
    pp = info["ppl_params"]
    df = heldout_nll(model, spec, tok, sources, [Mask("none", (), dict(rep=0, k_set=0, heads="[]"))] + list(sets),
                     mode=task["mode"], mean_z=mean_z, early=int(pp["early"]), batch_size=int(pp["batch_size"]))
    df = _finish(df, task, PPL_COLUMNS)
    for (lab, rep), g in df.groupby(["set", "rep"], sort=False):
        if rep == 0 or lab.startswith(("top", "selected", "none")):
            print(f"  ppl {lab}[{rep}]: " + " ".join(f"{s}={x.nll_sum.sum() / x.n_tok.sum():.3f}"
                                                   for s, x in g.groupby("source")), flush=True)
    info["ppl_seconds"] = round(time.time() - t1, 1)
    return df, info




# ============================================================================ launcher: tasks / run
def _plan_dims(spec: ModelSpec) -> tuple[int, int]:
    e = spec.expect
    if "n_layers" in e and "n_heads" in e:
        return e["n_layers"], e["n_heads"]
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(spec.hf_id, local_files_only=os.environ.get("HF_HUB_OFFLINE", "0") == "1")
    return cfg.num_hidden_layers, cfg.num_attention_heads


def _size(model: str) -> float:
    return next((v for k, v in SIZE.items() if f"-{k}" in model), 1.2)


def _root(exp: str, model: str, rev: str, dtype: str, mode: str, sub: str = "ablation") -> Path:
    return DATA / "results" / sub / exp / model / rev.replace(":", "_") / f"{dtype}-{mode}"


BLOCK_KEYS = ("name", "kind", "models", "dtypes", "modes")


def tasks(exp: dict) -> list[dict]:
    """exp: name, behavior {exp, len, n, decoding, pool}, blocks: list of {name, kind: ablate | topk, models: {key: grid or
    list}, dtypes, modes, ...}. Other block keys:
    ablate: layer_chunk, n_prompts, conditions, natural_conds, region_conds, readout_ks, icl_ks, n_ref, ref_conds,
            token_budget, max_rows
    topk:   ks, n_random, n_random_lm, seed, score {mode, condition, ks, split}, gen {n, conds, max_new_tokens,
            batch_size, save_gen}, ppl (+ the ablate keys)"""
    out = []
    for block in exp["blocks"]:
        kind = block.get("kind", "ablate")
        assert kind in ("ablate", "topk"), kind
        params = {k: v for k, v in block.items() if k not in BLOCK_KEYS}
        for mkey, sel in block["models"].items():
            spec = load_spec(mkey)
            L, H = _plan_dims(spec)
            for rev in _revisions(spec, sel):
                for bd in block.get("dtypes", [None]):
                    dtype = _dtype_for(spec, rev, bd)
                    for mode in block.get("modes", ["zero"]):
                        assert mode in MODES, mode
                        if mode == "freeze_rms" and not spec.paths["post_attn_norm"]:
                            raise ValueError(f"freeze_rms is only defined for post-norm families, not {mkey}")
                        base = dict(kind=kind, exp=exp["name"], block=block.get("name", kind), model=mkey, rev=rev,
                                    step=spec.revision(rev).step, dtype=dtype, mode=mode,
                                    behavior=dict(exp.get("behavior", {})), pool=exp.get("pool",
                                    exp.get("behavior", {}).get("pool", "prompts/minipile_pool.parquet")),
                                    n_layers=L, n_heads=H, params=params)
                        if kind == "ablate":
                            c = int(block.get("layer_chunk", 4))
                            for a in range(0, L, c):
                                b = min(L, a + c)
                                out.append(dict(base, layers=[a, b], out=str(
                                    _root(exp["name"], mkey, rev, dtype, mode) / f"L{a:02d}-{b:02d}")))
                        else:
                            out.append(dict(base, layers=None, out=str(
                                _root(exp["name"], mkey, rev, dtype, mode, "ablation_sets") / f"topk-{base['block']}")))
    for t in out:
        t["cost"] = round(_task_cost(t), 3)
    out.sort(key=lambda t: (-t["cost"], t["model"], t["rev"], t["mode"], str(t["layers"])))
    for i, t in enumerate(out):
        t["task_id"] = i
    dirs = [t["out"] for t in out]
    assert len(dirs) == len(set(dirs)), "two tasks would write the same directory"
    return out


def _task_cost(t: dict) -> float:
    """Relative cost, only used to balance the shards."""
    p, beh = t["params"], t["behavior"]
    unit = (0.3 + _size(t["model"])) * DT_COST[t["dtype"]] / 1e6
    seq_tok = p.get("n_prompts", beh.get("n", 1000)) * (len(p.get("region_conds", ())) + 1) * (64 + beh.get("len", 256))
    L, H = t["n_layers"], t["n_heads"]
    if t["kind"] == "ablate":
        a, b = t["layers"]
        return unit * TF_FACTOR * seq_tok * ((b - a) * H + 1) * (L - a) / L
    g = p.get("gen", {})
    conds = g.get("conds", ("raw32", "icl"))
    gen_tok = g.get("n", 500) * len(conds) * g.get("max_new_tokens", 256)
    ppl = 0.15 * gen_tok / len(conds) if p.get("ppl") else 0.0
    n_sets = len(p.get("ks", (1, 2, 4, 8, 16, 32))) * (1 + p.get("n_random", 5) + p.get("n_random_lm", 0))
    return unit * (n_sets + 1) * (gen_tok + TF_FACTOR * seq_tok + ppl)


def find_behavior_dir(beh: dict, model: str, rev: str, dtype: str) -> Path:
    """{DATA}/results/behavior/{exp}/{model}/{rev}/{dtype}-L{len}-N{n}-B{batch}[-{pool}]/{decoding}. The dtype is
    the task's (same number format as the behaviour run) unless beh['dtype'] overrides; beh['dir'] wins."""
    import re
    if beh.get("dir"):
        return Path(beh["dir"])
    base = DATA / "results" / "behavior" / beh["exp"] / model / rev.replace(":", "_")
    dt = beh.get("dtype", dtype)
    pool = Path(beh.get("pool", "prompts/minipile_pool.parquet")).stem.replace("minipile_pool", "mp")
    B = str(beh["batch"]) if beh.get("batch") else r"\d+"
    pat = re.compile(rf"{dt}-L{beh['len']}-N{beh['n']}-B{B}(-{pool})?" if pool == "mp"
                     else rf"{dt}-L{beh['len']}-N{beh['n']}-B{B}-{pool}")
    dec = beh.get("decoding", "greedy")
    cands = sorted(d / dec for d in base.glob("*") if pat.fullmatch(d.name) and (d / dec / "_DONE.json").exists())
    if len(cands) != 1:
        raise FileNotFoundError(f"need exactly one finished behaviour run for {model}@{rev} {dt} "
                                f"({pat.pattern}/{dec} under {base}); found {[str(c) for c in cands]}")
    return cands[0]


def _bos(tok, spec):
    return [tok.bos_token_id] if spec.add_bos and tok.bos_token_id is not None else []


def _prep_tf(task, spec, model, tok):
    """Stored behaviour rows of the first n_prompts prompts (pool rank) -> TFInputs; also returns the pool,
    the behaviour meta and the scored prompt ids."""
    from repetition.attribution.nullfix import fix_null_competitors
    from repetition.attribution.positions import load_run, prompt_ids, token_counts
    from repetition.core.prompts import load_pool
    p = task["params"]
    run_dir = find_behavior_dir(task["behavior"], task["model"], task["rev"], task["dtype"])
    rows, bmeta = load_run(run_dir)
    pool_path = Path(task["pool"])
    pool = pd.read_parquet(pool_path if pool_path.is_absolute() else DATA / pool_path)
    ranks = sorted({(int(r["pool_rank"]), int(r["prompt_id"])) for r in rows})
    n = int(p.get("n_prompts", len(ranks)))
    keep = {pid for _, pid in ranks[:n]}
    rows = [r for r in rows if int(r["prompt_id"]) in keep]
    natural_conds = tuple(p.get("natural_conds", ("raw32", "raw64")))
    region_conds = tuple(p.get("region_conds", ()))
    conds = sorted(set(natural_conds) | set(region_conds) | {"raw32", "icl"})
    prompts = prompt_ids(tok, pool[pool.prompt_id.isin(keep)], conds, spec.add_bos)
    # null frequency bins: the same counts as dla_sweep.build_for_task (the behaviour run's first n pool prompts,
    # its conditions + natural_conds + icl), so DLA and ablation draw identical null tokens for the same readout
    n_beh = int(bmeta.get("task", {}).get("n", task["behavior"].get("n", len(ranks))))
    beh_conds = list((bmeta.get("task") or {}).get("conditions") or [])
    c_conds = [c for c in dict.fromkeys(beh_conds + list(natural_conds) + ["icl"]) if c in ("raw32", "raw64", "icl")]
    V = model.config.vocab_size
    counts = token_counts(prompt_ids(tok, load_pool(pool_path if pool_path.is_absolute() else DATA / pool_path, n_beh),
                                     c_conds, spec.add_bos).values(), V)
    inputs = build_tf_inputs(rows, prompts, eos_id=tok.eos_token_id, bos=_bos(tok, spec),
                             vocab_size=model.config.vocab_size,
                             conditions=tuple(p.get("conditions", ("natural", "icl", "cycle_icl", "nocycle", "null"))),
                             natural_conds=natural_conds, region_conds=region_conds,
                             ks=tuple(p.get("readout_ks", (0, 1, 2, 3))),
                             icl_ks=tuple(p.get("icl_ks", (1, 2, 3))), seed=int(p.get("seed", 0)), counts=counts)
    if len(inputs.readouts) and (inputs.readouts.condition == "null").any():
        inputs.readouts, nf = fix_null_competitors(model, spec, tok, inputs.seqs, inputs.readouts, counts,
                                                   int(p.get("seed", 0)))
        inputs.null_fix = nf
    return inputs, pool, bmeta, run_dir, keep


def _mean_z_for(task, spec, model, tok, pool, bmeta, scored: set):
    """Mean z over a separate reference set (pool ranks n_behaviour .. n_behaviour + n_ref), cached per
    (exp, model, rev, dtype) as mean_z.npz with the reference prompt ids."""
    from repetition.core.prompts import condition_ids
    p = task["params"]
    n_beh = int(bmeta.get("task", {}).get("n", task["behavior"].get("n", 0)))
    n_ref = int(p.get("n_ref", 500))
    ref_conds = list(p.get("ref_conds", ["raw64"]))
    cache = Path(task["out"]).parent.parent / f"{task['dtype']}-mean_z" / "mean_z.npz"
    ref = pool.sort_values("pool_rank").iloc[n_beh:n_beh + n_ref]
    ids = ref.prompt_id.astype(int).tolist()
    assert len(ids) == n_ref, f"pool too small for {n_ref} reference prompts after rank {n_beh}"
    assert not set(ids) & scored, "mean-ablation reference prompts overlap the scored prompts"
    if cache.exists():
        try:
            z = np.load(cache, allow_pickle=False)
            if z["ref_ids"].tolist() == ids and z["ref_conds"].tolist() == ref_conds:
                return torch.from_numpy(z["mean_z"]), dict(mean_ref_ids=ids, mean_ref_conds=ref_conds,
                                                           mean_cache=str(cache))
        except Exception as e:      # noqa: BLE001 - a corrupt / half-written cache is recomputed
            print(f"  mean_z cache unreadable ({type(e).__name__}: {e}); recomputing", flush=True)
    seqs = [s for c in ref_conds for s in condition_ids(tok, ref, c, spec.add_bos)]
    mz = compute_mean_z(model, spec, tok, seqs)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f"mean_z{_tmp_suffix()}.npz")
    np.savez_compressed(tmp, mean_z=mz.cpu().numpy(), ref_ids=np.array(ids), ref_conds=np.array(ref_conds))
    os.replace(tmp, cache)
    return mz, dict(mean_ref_ids=ids, mean_ref_conds=ref_conds, mean_cache=str(cache))


def _tmp_suffix() -> str:
    """Unique across hosts / containers (PIDs are namespaced per container, so os.getpid() alone collides)."""
    import socket
    import uuid
    return f".tmp{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def _finish(df: pd.DataFrame, task: dict, cols: list) -> pd.DataFrame:
    df = df.assign(model=task["model"], revision=task["rev"], step=task.get("step"), dtype=task["dtype"],
                   mode=task["mode"])
    for c in df.columns:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32)
    rest = [c for c in df.columns if c not in cols]
    return df[[c for c in cols if c in df.columns] + rest]


def _write(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + _tmp_suffix())
    df.to_parquet(tmp, compression="zstd", index=False)
    os.replace(tmp, path)


def _skip_counts(sk: pd.DataFrame) -> dict:
    if sk is None or not len(sk):
        return {}
    return {f"{a}|{b}": int(n) for (a, b), n in sk.groupby(["condition", "reason"]).size().items()}


def _env() -> dict:
    return dict(gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu")


def _run_ablate(task, spec, model, tok, meta):
    from repetition.core.io import mark_done
    p = task["params"]
    t0 = time.time()
    inputs, pool, bmeta, run_dir, scored = _prep_tf(task, spec, model, tok)
    mean_z, extra = (None, {})
    if task["mode"] == "mean":
        mean_z, extra = _mean_z_for(task, spec, model, tok, pool, bmeta, scored)
    L, H, _ = _dims(model, spec)
    a, b = task["layers"]
    df, info = teacher_forced(model, spec, tok, inputs, single_head_masks(range(a, b), H), mode=task["mode"],
                              mean_z=mean_z, token_budget=p.get("token_budget"), max_rows=p.get("max_rows"),
                              resume=p.get("resume", True), progress=True)
    df = _finish(df, task, TF_COLUMNS)
    out = Path(task["out"])
    _write(df, out / "ablate.parquet")
    mark_done(out, rows=len(df), seconds=round(time.time() - t0, 1), behavior_dir=str(run_dir),
              n_prompts=len(scored), n_readouts=len(inputs.readouts), n_region_seqs=len(inputs.regions),
              null_fix=getattr(inputs, "null_fix", None),
              skipped=_skip_counts(inputs.skipped), task=task, **info, **extra, **_env(), **meta)
    print(f"  {task['model']}@{task['rev']} {task['mode']} L{a}-{b}: {len(df)} rows, null_err {info['null_err']:.2g}, "
          f"{time.time() - t0:.0f}s", flush=True)


def gen_pool(task) -> tuple[pd.DataFrame, dict]:
    """The prompts for generation: half B (stats.split_ab) of the scored prompts, at most gen.n of them. The heads are
    ranked on half A."""
    from repetition.stats import split_ab
    p = task["params"]
    pool_path = Path(task["pool"])
    pool = pd.read_parquet(pool_path if pool_path.is_absolute() else DATA / pool_path).sort_values("pool_rank")
    sc = pool.reset_index(drop=True).iloc[:int(p.get("n_prompts", task["behavior"].get("n", 1000)))]
    sel = sc[split_ab(sc.prompt_id.to_numpy(), SPLIT_SEED) == "B"].iloc[:int(p.get("gen", {}).get("n", 500))]
    assert len(sel), "no generation prompts"
    return sel.reset_index(drop=True), dict(gen_n_prompts=len(sel))


def _gen_prompts(task, spec, tok):
    from repetition.core.prompts import condition_ids
    g = task["params"].get("gen", {})
    pool, _ = gen_pool(task)
    items = []
    for c in g.get("conds", ["raw32", "icl"]):
        for (pid, rank), ids in zip(zip(pool.prompt_id, pool.pool_rank), condition_ids(tok, pool, c, spec.add_bos)):
            items.append((int(pid), int(rank), c, ids))
    return items, g


def _gen_frame(spec, model, tok, items, s: Mask, mode, mean_z, g) -> pd.DataFrame:
    """Generate items [(prompt_id, pool_rank, cond, ids)] with s ablated -> one row per prompt."""
    prompts = [x[3] for x in items]
    res = generate_ablated(model, spec, tok, prompts, list(s.heads), mode=mode, mean_z=mean_z,
                           max_new_tokens=int(g.get("max_new_tokens", 256)), batch_size=int(g.get("batch_size", 64)))
    d = pd.DataFrame(dict(prompt_id=[x[0] for x in items], pool_rank=[x[1] for x in items],
                          cond=[x[2] for x in items], **{k: [r[k] for r in res] for k in
                          ("repeats", "period", "onset", "n_copies", "time", "event", "gen_len", "eos_pos")}))
    if g.get("save_gen"):                                # generated token ids, to read the text (params.gen.save_gen)
        d["gen_ids"] = [[int(t) for t in r["gen"]] for r in res]
    # an icl generation repeats only if its loop is the prompt P (ids = bos + P + P); repeats_any = any loop
    d["repeats_any"] = d.repeats
    nb = int(bool(spec.add_bos and tok.bos_token_id is not None))
    icl = (d.cond == "icl").to_numpy()
    if icl.any():
        d.loc[icl, "repeats"] = [bool(r["repeats"]) and loop_is_prompt(r["cycle"], x[3][nb:nb + (len(x[3]) - nb) // 2])
                                 for r, x, c in zip(res, items, icl) if c]
        d.loc[icl & ~d.repeats.to_numpy(), "event"] = 0
        d.loc[icl & ~d.repeats.to_numpy(), "time"] = int(g.get("max_new_tokens", 256))
    return d


def _gen_rows(task, spec, model, tok, sets: list[Mask], mean_z):
    from repetition.stats import split_ab
    items, g = _gen_prompts(task, spec, tok)
    frames = []
    for s in [Mask("none", (), dict(rep=0, k_set=0, heads="[]"))] + sets:
        t1 = time.time()
        d = _gen_frame(spec, model, tok, items, s, task["mode"], mean_z, g)
        d["set"] = s.label
        d["rep"] = s.meta.get("rep", 0)
        d["k_set"] = s.meta.get("k_set", len(s.heads))
        d["heads"] = s.meta.get("heads", json.dumps([list(x) for x in s.heads]))
        frames.append(d)
        print(f"  gen {s.label} k={len(s.heads)}: " + " ".join(
            f"{c}={v:.3f}" for c, v in d.groupby("cond").repeats.mean().items()) + f" ({time.time() - t1:.0f}s)",
            flush=True)
    df = pd.concat(frames, ignore_index=True)
    df["split"] = split_ab(df.prompt_id.to_numpy(), SPLIT_SEED)
    assert (df.split == "B").all(), "generation prompts must come from split B"
    return _finish(df, task, GEN_COLUMNS)


def load_tf_outputs(exp: str, model: str, rev: str, dtype: str, mode: str, n_layers: Optional[int] = None,
                    root: Optional[Path] = None) -> pd.DataFrame:
    """All finished ablate chunks of one (exp, model, rev, dtype, mode); asserts every layer is present."""
    from repetition.core.io import is_done
    r = root or _root(exp, model, rev, dtype, mode)
    parts = [pd.read_parquet(d / "ablate.parquet") for d in sorted(r.glob("L*-*")) if is_done(d)]
    if not parts:
        raise FileNotFoundError(f"no finished teacher-forced ablation under {r}")
    df = pd.concat(parts, ignore_index=True)
    if n_layers is not None:
        have = set(df.layer[df.n_ablated == 1].unique())
        assert have >= set(range(n_layers)), f"missing layers {sorted(set(range(n_layers)) - have)} under {r}"
    return df


def _source_df(task, src: dict, model) -> pd.DataFrame:
    L = model.config.num_hidden_layers
    return load_tf_outputs(src.get("exp", task["exp"]), task["model"], task["rev"], src.get("dtype", task["dtype"]),
                           src.get("mode", task["mode"]), L, Path(src["root"]) if src.get("root") else None)


def _run_topk(task, spec, model, tok, meta):
    from repetition.core.io import mark_done
    p = task["params"]
    t0 = time.time()
    if "scores" in p:            # explicit ranking: [[layer, head, score], ...]
        scores = pd.DataFrame(p["scores"], columns=["layer", "head", "score"]).sort_values("score", ascending=False)
    else:
        sc = p.get("score", {})
        scores = head_scores(_source_df(task, sc, model), sc.get("condition", "natural"), sc.get("ks", [1, 2, 3]),
                             sc.get("split", "A"))
    L, H, _ = _dims(model, spec)
    sets = topk_sets(scores, p.get("ks", [1, 2, 4, 8, 16, 32]), int(p.get("n_random", 5)), int(p.get("seed", 0)),
                    [(l, h) for l in range(L) for h in range(H)], n_random_lm=int(p.get("n_random_lm", 0)))
    inputs, pool, bmeta, run_dir, scored = _prep_tf(task, spec, model, tok)
    mean_z, extra = (None, {})
    if task["mode"] == "mean":
        mean_z, extra = _mean_z_for(task, spec, model, tok, pool, bmeta, scored)
    tf, info = teacher_forced(model, spec, tok, inputs, sets, mode=task["mode"], mean_z=mean_z,
                              token_budget=p.get("token_budget"), max_rows=p.get("max_rows"),
                              resume=p.get("resume", True), progress=True)
    out = Path(task["out"])
    _write(_finish(tf, task, TF_COLUMNS), out / "tf.parquet")
    gen = _gen_rows(task, spec, model, tok, sets, mean_z)
    ppl, pinfo = _run_ppl(task, spec, model, tok, sets, mean_z)
    if ppl is not None:
        _write(ppl, out / "ppl.parquet")
    _write(gen, out / "gen.parquet")
    mark_done(out, rows_tf=len(tf), rows_gen=len(gen), seconds=round(time.time() - t0, 1), behavior_dir=str(run_dir),
              **pinfo,
              ranking=[[int(l), int(h), float(s)] for l, h, s in zip(scores.layer, scores["head"], scores.score)],
              skipped=_skip_counts(inputs.skipped), null_fix=getattr(inputs, "null_fix", None),
              **gen_pool(task)[1], task=task, **info, **extra, **_env(), **meta)


def run(task: dict, loader=None) -> None:
    """Run one task (skipped if its _DONE.json exists). loader(spec, rev, dtype) -> (model, tok, meta)."""
    from repetition.core.io import is_done
    if is_done(task["out"]):
        print(f"skip (done) {task['out']}", flush=True)
        return
    spec = load_spec(task["model"])
    if loader is None:
        from repetition.core.load import load as loader
    model, tok, meta = loader(spec, task["rev"], task["dtype"])
    try:
        {"ablate": _run_ablate, "topk": _run_topk}[task["kind"]](task, spec, model, tok, meta)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
