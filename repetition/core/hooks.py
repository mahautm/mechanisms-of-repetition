"""Per-head unit z_h = the head's slice of the o_proj input ([B, T, H*hd]).

o_proj_prehook: ablate heads (zero, or replace by a stored mean) before heads are mixed.
capture_z:      record z for chosen layers (used by DLA and mean-ablation statistics).
head_contribution: c_h = z_h @ W_O[:, h*hd:(h+1)*hd].T, so sum_h c_h + b_O == o_proj(z).
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

from .arch import ModelSpec, get_module


def _o_proj(model, spec: ModelSpec, layer: int):
    return get_module(model, spec.paths["o_proj"].format(i=layer))


def o_proj_prehook(heads: list[int], head_dim: int, mode: str = "zero", mean: torch.Tensor | None = None,
                   rows: torch.Tensor | None = None):
    """heads: indices to ablate. mean: [H*hd] (mode='mean'). rows: bool [B] selecting which batch
    rows are ablated (others are left clean, e.g. null rows sharing the batch)."""
    def hook(module, args):
        x = args[0].clone()
        sel = slice(None) if rows is None else rows.to(x.device)
        for h in heads:
            s = slice(h * head_dim, (h + 1) * head_dim)
            if mode == "zero":
                x[sel, :, s] = 0
            elif mode == "mean":
                x[sel, :, s] = mean[s].to(x.dtype)
            else:
                raise ValueError(mode)
        return (x, *args[1:])
    return hook


@contextmanager
def ablate(model, spec: ModelSpec, layer: int, heads: list[int], head_dim: int, **kw):
    h = _o_proj(model, spec, layer).register_forward_pre_hook(o_proj_prehook(heads, head_dim, **kw))
    try:
        yield
    finally:
        h.remove()


@contextmanager
def capture_z(model, spec: ModelSpec, layers: list[int]):
    store: dict[int, torch.Tensor] = {}
    hs = []
    for l in layers:
        def hook(module, args, l=l):
            store[l] = args[0].detach()
        hs.append(_o_proj(model, spec, l).register_forward_pre_hook(hook))
    try:
        yield store
    finally:
        for h in hs:
            h.remove()


def head_contribution(model, spec: ModelSpec, layer: int, z: torch.Tensor, n_heads: int) -> torch.Tensor:
    """z [..., H*hd] -> c [..., H, d_model] (bias excluded)."""
    W = _o_proj(model, spec, layer).weight            # [d_model, H*hd]
    hd = W.shape[1] // n_heads
    zh = z.reshape(*z.shape[:-1], n_heads, hd)
    Wh = W.reshape(W.shape[0], n_heads, hd)           # [d, H, hd]
    return torch.einsum("...hk,dhk->...hd", zh.to(W.dtype), Wh)
