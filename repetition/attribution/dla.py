"""Direct logit attribution with a frozen final-norm scale.

The final norm's scale sigma is computed from the real x_L at each position and frozen:
  layernorm           (gpt_neox) sigma = sqrt(var(x_L) + eps), centering, gamma and beta
  layernorm_noaffine  (olmo)     same, gamma = 1, beta = 0, eps = 1e-5 (OlmoLayerNorm hard-codes it)
  rmsnorm             (olmo2, llama) sigma = sqrt(mean(x_L^2) + eps), no centering, gamma only
Then for every component c of x_L (capture.Components.stack()) and token v:
  DLA_c[v] = W_U[v] . (gamma * center(c) / sigma)
plus constant components 'final_norm_bias' (W_U[v] . beta) and 'unembed_bias' (lm_head bias), when present.
Sum_c DLA_c[v] + constants == the real logit of v, asserted (float32 models).
LD_c = DLA_c[ctok] - DLA_c[ntok] is additive: Sum_c LD_c (incl. constants) == total_ld == the real margin.

Optional exact direct effect (direct=True): DE_c[v] = logit[v] - W_U[v] . norm(x_L - c), with norm re-computed
(sigma not frozen) on x_L minus that one component; the rest of the network is untouched. Constants get NaN.

Only the W_U rows of ctok, ntok and ntok_all are used.

Public API
  final_norm_params(model, spec) -> FinalNorm
  run_dla(model, spec, tok, seqs, readouts, *, batch_size=16, token_budget=None, padding_side="left",
          direct=False, check=True) -> pd.DataFrame (long; columns in LONG_COLUMNS [+ DE_COLUMNS])
  readout_table(long_df) -> one row per readout (READOUT_COLUMNS)

`readouts` is positions.Readouts.table (or any DataFrame with seq_idx, pos, ctok; optional excl_tok,
cycle_toks and the ID columns). ntok = argmax of the real logits over v not in {ctok, excl_tok}
(excl_tok defaults to ctok; null rows use the paired natural ctok so they share its competitor);
ntok_all additionally excludes cycle_toks (the variant). The model's argmax is compared with the stored next
token seqs[seq_idx][pos + 1]: `mismatch` is recorded per readout and nothing is dropped.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import torch

from repetition.core.arch import ModelSpec, get_module
from repetition.core.generate import batches_by_length

from .capture import REL_TOL, ComponentCapture, pad_batch

ID_COLUMNS = ["readout_id", "prompt_id", "cond", "condition", "k", "pos"]
LONG_COLUMNS = ID_COLUMNS + ["layer", "head", "component", "dla_ctok", "dla_ntok", "ld", "ld_all",
                             "total_ld", "margin", "mismatch"]
DE_COLUMNS = ["de_ctok", "de_ntok", "de_ld"]
READOUT_COLUMNS = ID_COLUMNS + ["ctok", "ntok", "ntok_all", "argmax", "stored_tok", "mismatch", "total_ld",
                                "margin", "margin_all", "recon_err"]


@dataclass
class FinalNorm:
    kind: str                         # layernorm | layernorm_noaffine | rmsnorm
    gamma: Optional[torch.Tensor]     # [d] float32 or None
    beta: Optional[torch.Tensor]      # [d] float32 or None
    eps: float

    @property
    def center(self) -> bool:
        return self.kind.startswith("layernorm")

    def sigma(self, x: torch.Tensor) -> torch.Tensor:
        """Frozen scale [..., 1] from x [..., d] (float32)."""
        if self.center:
            return torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + self.eps)
        return torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        y = (x - x.mean(-1, keepdim=True) if self.center else x) / self.sigma(x)
        if self.gamma is not None:
            y = y * self.gamma
        if self.beta is not None:
            y = y + self.beta
        return y


def final_norm_params(model, spec: ModelSpec) -> FinalNorm:
    m = get_module(model, spec.paths["final_norm"])
    kind = spec.paths["norm_type"]
    w = getattr(m, "weight", None)
    b = getattr(m, "bias", None)
    eps = getattr(m, "eps", None) or getattr(m, "variance_epsilon", None)
    if kind == "layernorm_noaffine":
        assert w is None and b is None, "OLMo final norm expected to be non-affine"
        eps = 1e-5 if eps is None else eps
    assert eps is not None, f"no eps on {type(m).__name__}"
    if kind == "rmsnorm":
        assert b is None
    return FinalNorm(kind, None if w is None else w.detach().float(), None if b is None else b.detach().float(),
                     float(eps))


def _gather_rows(W: torch.Tensor, toks: torch.Tensor) -> torch.Tensor:
    return W[toks].float()      # [P, T, d]


def _dla_batch(comps: torch.Tensor, x_L: torch.Tensor, fn: FinalNorm, Wt: torch.Tensor,
               ub: Optional[torch.Tensor], direct: bool):
    """comps [P, C, d], x_L [P, d], Wt [P, T, d] (W_U rows), ub [P, T] or None.
    Returns dla [P, C, T], consts {name: [P, T]}, de [P, C, T] or None."""
    sig = fn.sigma(x_L)                                   # [P, 1]
    Wg = Wt * fn.gamma if fn.gamma is not None else Wt    # gamma folded into the readout direction
    if fn.center:                                         # centering is self-adjoint: center the readout instead
        Wg = Wg - Wg.mean(-1, keepdim=True)
    dla = torch.einsum("pcd,ptd->pct", comps, Wg) / sig[:, :, None]
    consts = {}
    if fn.beta is not None:
        consts["final_norm_bias"] = Wt @ fn.beta          # [P, T]
    if ub is not None:
        consts["unembed_bias"] = ub
    de = None
    if direct:
        A = torch.einsum("pd,ptd->pt", x_L, Wg)                         # Wg . x_L  (Wg centered if LN)
        B = torch.einsum("pcd,ptd->pct", comps, Wg)
        y = x_L[:, None, :] - comps                                     # [P, C, d]
        sig_y = fn.sigma(y)                                             # [P, C, 1]
        de = A[:, None, :] / sig[:, :, None] - (A[:, None, :] - B) / sig_y
    return dla, consts, de


def _argmax_excluding(logits: torch.Tensor, excl: list[list[int]]) -> torch.Tensor:
    x = logits.clone()
    for i, e in enumerate(excl):
        x[i, list(e)] = float("-inf")
    return x.argmax(-1)


@torch.no_grad()
def run_dla(model, spec: ModelSpec, tok, seqs: list[list[int]], readouts: pd.DataFrame, *, batch_size: int = 16,
            token_budget: Optional[int] = None, padding_side: str = "left", direct: bool = False,
            check: bool = True) -> pd.DataFrame:
    """Teacher-forced DLA at every readout. One forward per batch of sequences (each sequence truncated after
    its last readout position); several readouts may share a sequence.

    Returns the long DataFrame (one row per readout x component, LONG_COLUMNS [+ DE_COLUMNS if direct]) with
    readout-level columns ctok, ntok, ntok_all, argmax, stored_tok, margin_all, recon_err appended
    (readout_table() extracts them). component in {embed, head, attn_bias, mlp, final_norm_bias, unembed_bias};
    layer = -1 for embed, n_layers for the constants; head = -1 except for heads."""
    cap = ComponentCapture(model, spec, check=check)
    fn = final_norm_params(model, spec)
    W = cap.unembed.weight
    ubias = getattr(cap.unembed, "bias", None)
    dev = W.device
    fp32 = cap.dtype == torch.float32
    ro = readouts.reset_index(drop=True)
    if "readout_id" not in ro.columns:
        ro = ro.assign(readout_id=np.arange(len(ro)))
    for c, d in (("prompt_id", -1), ("cond", ""), ("condition", ""), ("k", -1)):
        if c not in ro.columns:
            ro[c] = d
    excl = ro.excl_tok if "excl_tok" in ro.columns else ro.ctok
    cyc = ro.cycle_toks if "cycle_toks" in ro.columns else pd.Series([None] * len(ro))
    seq_len = np.array([len(seqs[s]) for s in ro.seq_idx])
    bad = ro.readout_id[(ro.pos.to_numpy() + 1 >= seq_len) | (ro.pos.to_numpy() < 0)]
    assert bad.empty, f"readouts without a next token / negative pos: {bad.tolist()[:5]}"
    by_seq = ro.groupby("seq_idx").indices                        # seq_idx -> readout row numbers
    sidx = list(by_seq)
    lengths = [int(ro.pos.iloc[by_seq[s]].max()) + 1 for s in sidx]

    out_rows, out_ro = [], []
    labels = None
    for bidx in batches_by_length(lengths, batch_size, 0, token_budget):
        bseqs = [seqs[sidx[j]][: lengths[j]] for j in bidx]
        ids, mask, posids, offs = pad_batch(bseqs, tok.pad_token_id, padding_side, dev)
        ridx, rows, cols = [], [], []
        for bj, j in enumerate(bidx):
            for ri in by_seq[sidx[j]]:
                ridx.append(ri)
                rows.append(bj)
                cols.append(offs[bj] + int(ro.pos.iloc[ri]))
        comp = cap(ids, mask, torch.tensor(rows, device=dev), torch.tensor(cols, device=dev), posids)
        real = cap.logits(comp)                                   # [P, V]
        C, labels = comp.stack()
        sub = ro.iloc[ridx]
        ctok = torch.tensor(sub.ctok.to_numpy(np.int64), device=dev)
        ex = [[int(a), int(b)] for a, b in zip(sub.ctok, excl.iloc[ridx])]
        ntok = _argmax_excluding(real, ex)
        ex_all = [e + list(c if c is not None else []) for e, c in zip(ex, cyc.iloc[ridx])]
        ntok_all = _argmax_excluding(real, ex_all)
        toks = torch.stack([ctok, ntok, ntok_all], 1)             # [P, 3]
        Wt = _gather_rows(W, toks)
        ub = ubias.float()[toks] if ubias is not None else None
        dla, consts, de = _dla_batch(C, comp.x_L, fn, Wt, ub, direct)
        recon = dla.sum(1) + sum(consts.values()) if consts else dla.sum(1)
        ref = real.gather(1, toks)
        err = (recon - ref).abs().max(1).values                   # [P]
        if check and fp32:
            tol = REL_TOL * max(1.0, float(ref.abs().max()))
            assert float(err.max()) <= tol, f"{spec.key}: DLA does not reconstruct the logits ({float(err.max())})"
        # append constants as components
        cnames = list(consts)
        if cnames:
            dla = torch.cat([dla, torch.stack([consts[n] for n in cnames], 1)], 1)
            if de is not None:
                de = torch.cat([de, torch.full_like(dla[:, len(labels):], float("nan"))], 1)
        argmax = real.argmax(-1)
        stored = torch.tensor([seqs[r.seq_idx][r.pos + 1] for r in sub.itertuples()], device=dev)
        d = dla.cpu().numpy()                                     # [P, C', 3]
        ld = d[..., 0] - d[..., 1]
        ld_all = d[..., 0] - d[..., 2]
        margin = (ref[:, 0] - ref[:, 1]).cpu().numpy()
        margin_all = (ref[:, 0] - ref[:, 2]).cpu().numpy()
        total = ld.sum(1)
        mism = (argmax != stored).cpu().numpy()
        P, Cn = ld.shape
        block = {c: np.repeat(sub[c].to_numpy(), Cn) for c in ID_COLUMNS if c != "pos"}
        block["pos"] = np.repeat(sub.pos.to_numpy(), Cn)
        block.update(dla_ctok=d[..., 0].ravel(), dla_ntok=d[..., 1].ravel(), ld=ld.ravel(), ld_all=ld_all.ravel(),
                     total_ld=np.repeat(total, Cn), margin=np.repeat(margin, Cn), mismatch=np.repeat(mism, Cn),
                     _c=np.tile(np.arange(Cn), P))
        if de is not None:
            e = de.cpu().numpy()
            block.update(de_ctok=e[..., 0].ravel(), de_ntok=e[..., 1].ravel(), de_ld=(e[..., 0] - e[..., 1]).ravel())
        out_rows.append(pd.DataFrame(block))
        out_ro.append(pd.DataFrame(dict(readout_id=sub.readout_id.to_numpy(), ctok=sub.ctok.to_numpy(),
                                        ntok=ntok.cpu().numpy(), ntok_all=ntok_all.cpu().numpy(),
                                        argmax=argmax.cpu().numpy(), stored_tok=stored.cpu().numpy(),
                                        margin_all=margin_all, recon_err=err.cpu().numpy())))
    if not out_rows:
        return pd.DataFrame(columns=LONG_COLUMNS)
    nl = cap.dims["n_layers"]
    lab = pd.concat([labels, pd.DataFrame([dict(layer=nl, head=-1, component=n) for n in cnames])],
                    ignore_index=True)
    df = pd.concat(out_rows, ignore_index=True)
    df = df.join(lab.reset_index(drop=True), on="_c").drop(columns="_c")
    df = df.merge(pd.concat(out_ro, ignore_index=True), on="readout_id", how="left")
    df["component"] = df.component.astype("category")
    cols = LONG_COLUMNS + (DE_COLUMNS if direct else [])
    # rows: readouts in readout_id order; within a readout, components in capture.component_labels order
    # (embed, per layer heads 0..H-1, [attn_bias], mlp), then the constants
    return df[cols + [c for c in df.columns if c not in cols]].sort_values(
        "readout_id", kind="mergesort").reset_index(drop=True)


def readout_table(long_df: pd.DataFrame) -> pd.DataFrame:
    """One row per readout (ids, tokens, argmax mismatch, total_ld, real margins, reconstruction error)."""
    cols = [c for c in READOUT_COLUMNS if c in long_df.columns]
    return long_df.drop_duplicates("readout_id")[cols].reset_index(drop=True)
