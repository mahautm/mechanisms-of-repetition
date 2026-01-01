"""Synthetic step0: from_config with a fixed seed and a chosen init scheme.

Revision names: init:seed{k}:{scheme}
  hf    HF's _init_weights (normal(0, initializer_range) everywhere). NOT the training init.
  orig  the original training init, where implemented:
          gpt_neox: GPT-NeoX small_init (std sqrt(2/(5d))) on every linear and embedding,
                    wang_init (std 2/(L*sqrt(d))) on attention.dense and mlp.dense_4h_to_h,
                    biases 0, LayerNorm (1, 0).
  ref   per-tensor std copied from the published step0 of the same model (normal, mean 0;
        biases/norms copied as constants). Only a fallback for families whose original scheme
        is not implemented; requires the step0 revision in the cache.

"""
from __future__ import annotations

import math
import re

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from .arch import ModelSpec


def parse(name: str) -> tuple[int, str]:
    m = re.fullmatch(r"init:seed(\d+):(\w+)", name)
    if not m:
        raise ValueError(name)
    return int(m.group(1)), m.group(2)


def _config(spec: ModelSpec):
    return AutoConfig.from_pretrained(spec.hf_id)


@torch.no_grad()
def gpt_neox_orig_(model):
    cfg = model.config
    d, L = cfg.hidden_size, cfg.num_hidden_layers
    small = math.sqrt(2 / (5 * d))
    wang = 2 / (L * math.sqrt(d))
    for name, p in model.named_parameters():
        if p.ndim == 1:
            if "layernorm" in name or "layer_norm" in name:
                (p.fill_(1.0) if name.endswith("weight") else p.zero_())
            else:
                p.zero_()
        elif name.endswith("attention.dense.weight") or name.endswith("dense_4h_to_h.weight"):
            p.normal_(0, wang)
        else:
            p.normal_(0, small)
    return model


@torch.no_grad()
def ref_(model, ref_model):
    ref = dict(ref_model.named_parameters())
    for name, p in model.named_parameters():
        r = ref[name].float()
        if p.ndim == 1 or r.std() == 0:
            p.copy_(r)
        else:
            p.normal_(0, r.std().item())
    return model


def build_synthetic(spec: ModelSpec, name: str, ref_revision: str | None = None):
    seed, scheme = parse(name)
    cfg = _config(spec)
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    if scheme == "hf":
        return model
    torch.manual_seed(seed)
    if scheme == "orig":
        if spec.family == "gpt_neox":
            return gpt_neox_orig_(model)
        raise NotImplementedError(f"orig init not implemented for {spec.family}; use ref")
    if scheme == "ref":
        import os
        r0 = spec.revision(ref_revision) if ref_revision else spec.revisions[0]
        ref_model = AutoModelForCausalLM.from_pretrained(
            r0.repo, revision=r0.hf_rev, dtype=torch.float32,
            local_files_only=os.environ.get("HF_HUB_OFFLINE", "0") == "1")
        return ref_(model, ref_model)
    raise ValueError(scheme)
