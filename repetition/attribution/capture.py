"""ComponentCapture: one teacher-forced forward pass -> every additive component of x_L, at chosen positions.

x_L (the input to the final norm) is decomposed exactly as

    x_L = embed + sum_l [ sum_h head[l, h] + attn_bias[l] + mlp[l] ]

  head[l, h]   gpt_neox / olmo / llama: c_h = z_h @ W_O[:, h*hd:(h+1)*hd].T (core.hooks.head_contribution
               semantics; z_h = the head's slice of the o_proj input).
               olmo2 (post-sublayer RMSNorm): gamma_post * c_h / rms(o_l), with rms(o_l) taken from the real
               o_proj output o_l and frozen (Sum_h of these == post_attention_layernorm(o_l)).
  attn_bias[l] the o_proj bias b_O (gpt_neox only; zeros elsewhere). Constant over positions.
  mlp[l]       the MLP's residual write (olmo2: the post_feedforward_layernorm output).
  embed        the token embedding (all four families use RoPE, so there is no position embedding).

Asserted (float32 models; half-precision runs only record the errors in Components.errors):
  Sum_h c_h + b_O == o_proj output      (olmo2 also: Sum_h head[l, h] == post_attention_layernorm output)
  Sum of all components == x_L

Only the requested (row, column) positions are kept, so memory is P * (L*H + 2L + 2) * d floats.
All returned tensors are float32 on the model's device.

Public API
  pad_batch(seqs, pad_id, side="left") -> (input_ids, attention_mask, position_ids, offsets)
  ComponentCapture(model, spec)(input_ids, attention_mask, rows, cols, position_ids=None) -> Components
  Components.stack() -> ([P, C, d] tensor, component labels DataFrame: layer, head, component)
  component_labels(n_layers, n_heads, has_bias) -> DataFrame
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd
import torch

from repetition.core.arch import ModelSpec, get_module, resolve_arch

REL_TOL = 1e-4   # identities are asserted with atol = REL_TOL * max(1, max|reference|) (float32 only)


def pad_batch(seqs: list[list[int]], pad_id: int, side: str = "left", device=None):
    """Pad token lists into a batch. offsets[i] = column of seqs[i][0], so token t of sequence i sits at
    column offsets[i] + t. position_ids = cumsum(mask) - 1 (as in core.generate.score_prompts), which
    makes left padding position-equivalent to the unpadded sequence."""
    assert side in ("left", "right"), side
    width = max(len(s) for s in seqs)
    ids, mask, offs = [], [], []
    for s in seqs:
        n = width - len(s)
        if side == "left":
            ids.append([pad_id] * n + list(s))
            mask.append([0] * n + [1] * len(s))
            offs.append(n)
        else:
            ids.append(list(s) + [pad_id] * n)
            mask.append([1] * len(s) + [0] * n)
            offs.append(0)
    ids = torch.tensor(ids, device=device)
    mask = torch.tensor(mask, device=device)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    return ids, mask, pos, offs


def component_labels(n_layers: int, n_heads: int, has_bias: bool) -> pd.DataFrame:
    """Labels in Components.stack() order: embed, then per layer heads 0..H-1, [attn_bias], mlp.
    layer = -1 for the embedding; head = -1 for everything that is not a head."""
    rows = [dict(layer=-1, head=-1, component="embed")]
    for l in range(n_layers):
        rows += [dict(layer=l, head=h, component="head") for h in range(n_heads)]
        if has_bias:
            rows.append(dict(layer=l, head=-1, component="attn_bias"))
        rows.append(dict(layer=l, head=-1, component="mlp"))
    return pd.DataFrame(rows)


@dataclass
class Components:
    heads: torch.Tensor                 # [P, L, H, d] residual contribution per head (olmo2: post-norm, frozen rms)
    attn_bias: Optional[torch.Tensor]   # [L, d] b_O (gpt_neox) or None
    mlp: torch.Tensor                   # [P, L, d]
    embed: torch.Tensor                 # [P, d]
    x_L: torch.Tensor                   # [P, d] captured input of the final norm
    final_out: torch.Tensor             # [P, d] captured output of the final norm (lm_head input)
    o_out: torch.Tensor                 # [P, L, d] raw o_proj output (before any post norm)
    heads_raw: torch.Tensor             # [P, L, H, d] c_h before the olmo2 post norm (== heads elsewhere)
    attn_scale: Optional[torch.Tensor]  # [P, L, d] olmo2: gamma_post / rms(o_l) (frozen); None elsewhere
    errors: dict = field(default_factory=dict)   # max abs error of each identity

    @property
    def n_layers(self) -> int:
        return self.heads.shape[1]

    @property
    def n_heads(self) -> int:
        return self.heads.shape[2]

    def stack(self) -> tuple[torch.Tensor, pd.DataFrame]:
        """[P, C, d] in component_labels() order, and the labels."""
        P, L, H, d = self.heads.shape
        parts = [self.embed[:, None]]
        for l in range(L):
            parts.append(self.heads[:, l])
            if self.attn_bias is not None:
                parts.append(self.attn_bias[l].expand(P, 1, d))
            parts.append(self.mlp[:, l, None])
        return torch.cat(parts, 1), component_labels(L, H, self.attn_bias is not None)

    def residual_sum(self) -> torch.Tensor:
        s = self.embed + self.heads.sum((1, 2)) + self.mlp.sum(1)
        if self.attn_bias is not None:
            s = s + self.attn_bias.sum(0)
        return s


def _first(x):
    return x[0] if isinstance(x, tuple) else x


def _tol(ref: torch.Tensor) -> float:
    return REL_TOL * max(1.0, float(ref.abs().max()))


class ComponentCapture:
    """Hooks a loaded model (spec.family in core.arch.FAMILIES) and captures components at given positions.

        cap = ComponentCapture(model, spec)
        comp = cap(input_ids, attention_mask, rows, cols)     # rows/cols: LongTensor [P] into the padded batch

    The forward runs model.base_model (no lm_head over every position); the real logits at the positions are
    cap.logits(comp) = lm_head(final_out), the same Linear the model applies.
    `check` asserts the identities when the model's parameters are float32 (always recorded in comp.errors).
    """

    def __init__(self, model, spec: ModelSpec, check: bool = True):
        assert not model.training, "call model.eval(): dropout would break the decomposition"
        self.model, self.spec, self.check = model, spec, check
        self.dims = resolve_arch(model, spec)
        p = spec.paths
        L = self.dims["n_layers"]
        self.o_proj = [get_module(model, p["o_proj"].format(i=l)) for l in range(L)]
        self.mlp = [get_module(model, p["mlp_out"].format(i=l)) for l in range(L)]
        self.post_attn = [get_module(model, p["post_attn_norm"].format(i=l)) for l in range(L)] \
            if p["post_attn_norm"] else None
        self.post_mlp = [get_module(model, p["post_mlp_norm"].format(i=l)) for l in range(L)] \
            if p["post_mlp_norm"] else None
        self.embed = get_module(model, p["embed"])
        self.final_norm = get_module(model, p["final_norm"])
        self.unembed = get_module(model, p["unembed"])
        self.dtype = next(model.parameters()).dtype

    def logits(self, comp: Components) -> torch.Tensor:
        """Real logits [P, V] at the captured positions (lm_head in the model's dtype, returned as float32)."""
        return self.unembed(comp.final_out.to(self.dtype)).float()

    @torch.no_grad()
    def __call__(self, input_ids, attention_mask, rows, cols, position_ids=None) -> Components:
        dev = input_ids.device
        rows, cols = torch.as_tensor(rows, device=dev), torch.as_tensor(cols, device=dev)
        if position_ids is None:
            position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
        sel = lambda t: t[rows, cols].float()
        L, H, hd = self.dims["n_layers"], self.dims["n_heads"], self.dims["head_dim"]
        st: dict = {"z": [None] * L, "o": [None] * L, "mlp": [None] * L, "pa": [None] * L}
        hs = []
        try:
            hs.append(self.embed.register_forward_hook(lambda m, a, o: st.__setitem__("embed", sel(_first(o)))))
            hs.append(self.final_norm.register_forward_pre_hook(lambda m, a: st.__setitem__("x_L", sel(a[0]))))
            hs.append(self.final_norm.register_forward_hook(lambda m, a, o: st.__setitem__("fin", sel(_first(o)))))
            for l in range(L):
                hs.append(self.o_proj[l].register_forward_pre_hook(
                    lambda m, a, l=l: st["z"].__setitem__(l, sel(a[0]))))
                hs.append(self.o_proj[l].register_forward_hook(
                    lambda m, a, o, l=l: st["o"].__setitem__(l, sel(_first(o)))))
                mmod = self.post_mlp[l] if self.post_mlp else self.mlp[l]
                hs.append(mmod.register_forward_hook(lambda m, a, o, l=l: st["mlp"].__setitem__(l, sel(_first(o)))))
                if self.post_attn:
                    hs.append(self.post_attn[l].register_forward_hook(
                        lambda m, a, o, l=l: st["pa"].__setitem__(l, sel(_first(o)))))
            self.model.base_model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                                  use_cache=False)
        finally:
            for h in hs:
                h.remove()

        errors = {}
        heads_raw, heads, scales = [], [], []
        bias = None
        if self.o_proj[0].bias is not None:
            bias = torch.stack([o.bias.float() for o in self.o_proj])          # [L, d]
        for l in range(L):
            W = self.o_proj[l].weight.float()                                  # [d, H*hd]
            z = st["z"][l].reshape(-1, H, hd)
            c = torch.einsum("phk,dhk->phd", z, W.reshape(W.shape[0], H, hd))  # [P, H, d]
            o = st["o"][l]
            ref = c.sum(1) + (bias[l] if bias is not None else 0)
            errors[f"head_sum_L{l}"] = (float((ref - o).abs().max()), _tol(o))
            heads_raw.append(c)
            if self.post_attn:   # olmo2: residual write = gamma * o / rms(o); freeze rms from the real o
                nm = self.post_attn[l]
                s = nm.weight.float() * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + nm.variance_epsilon)
                scales.append(s)
                c = c * s[:, None, :]
                pa = st["pa"][l]
                errors[f"post_attn_sum_L{l}"] = (float((c.sum(1) - pa).abs().max()), _tol(pa))
            heads.append(c)
        comp = Components(heads=torch.stack(heads, 1), attn_bias=bias, mlp=torch.stack(st["mlp"], 1),
                          embed=st["embed"], x_L=st["x_L"], final_out=st["fin"], o_out=torch.stack(st["o"], 1),
                          heads_raw=torch.stack(heads_raw, 1),
                          attn_scale=torch.stack(scales, 1) if scales else None)
        errors["x_L"] = (float((comp.residual_sum() - comp.x_L).abs().max()), _tol(comp.x_L))
        comp.errors = {k: v[0] for k, v in errors.items()}
        if self.check and self.dtype == torch.float32:
            bad = {k: v for k, v in errors.items() if not v[0] <= v[1]}
            assert not bad, f"{self.spec.key}: decomposition identities fail (err, tol): {bad}"
        return comp
