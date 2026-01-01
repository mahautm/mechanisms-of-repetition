"""Model YAML -> ArchSpec. The family table is the one place that knows module paths.

`resolve_arch(model, spec)` only asserts the spec against model.config; nothing else in the
code base hard-codes gpt_neox / model.layers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import reduce
from pathlib import Path
from typing import Optional

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"

# {i} is the layer index. post_attn_norm/post_mlp_norm: OLMo-2 style norms applied to the
# sublayer output before it is added to the residual (None when the sublayer output is added raw).
FAMILIES = {
    "gpt_neox": dict(
        layers="gpt_neox.layers", o_proj="gpt_neox.layers.{i}.attention.dense",
        mlp_out="gpt_neox.layers.{i}.mlp", final_norm="gpt_neox.final_layer_norm",
        unembed="embed_out", embed="gpt_neox.embed_in", norm_type="layernorm",
        post_attn_norm=None, post_mlp_norm=None, o_proj_bias=True),
    "olmo": dict(
        layers="model.layers", o_proj="model.layers.{i}.self_attn.o_proj",
        mlp_out="model.layers.{i}.mlp", final_norm="model.norm", unembed="lm_head",
        embed="model.embed_tokens", norm_type="layernorm_noaffine",
        post_attn_norm=None, post_mlp_norm=None, o_proj_bias=False),
    "olmo2": dict(
        layers="model.layers", o_proj="model.layers.{i}.self_attn.o_proj",
        mlp_out="model.layers.{i}.mlp", final_norm="model.norm", unembed="lm_head",
        embed="model.embed_tokens", norm_type="rmsnorm",
        post_attn_norm="model.layers.{i}.post_attention_layernorm",
        post_mlp_norm="model.layers.{i}.post_feedforward_layernorm", o_proj_bias=False),
    "llama": dict(
        layers="model.layers", o_proj="model.layers.{i}.self_attn.o_proj",
        mlp_out="model.layers.{i}.mlp", final_norm="model.norm", unembed="lm_head",
        embed="model.embed_tokens", norm_type="rmsnorm",
        post_attn_norm=None, post_mlp_norm=None, o_proj_bias=False),
}
FAMILIES["olmo3"] = dict(FAMILIES["olmo2"])


@dataclass
class Revision:
    name: str                 # HF revision, or init:seed{k}:{scheme} for a synthetic init
    repo: str                 # HF id that holds it
    step: Optional[int]
    tokens: Optional[float]   # tokens seen (step * tokens_per_step), never parsed from the name

    @property
    def hf_rev(self) -> str:
        """HF revision to pass (a name may carry an @alias to tell repos apart)."""
        return self.name.split("@")[0]

    @property
    def synthetic(self) -> bool:
        return self.name.startswith("init:")


@dataclass
class ModelSpec:
    key: str
    hf_id: str
    family: str
    tokens_per_step: float
    pad_token_id: int
    dtype: str = "bfloat16"
    warmup_steps: Optional[int] = None
    hf_id_early: Optional[str] = None
    add_bos: bool = False
    bos_token_id: Optional[int] = None   # override for add_bos when the tokenizer defines no BOS (OLMo-1B-0724)
    expect: dict = field(default_factory=dict)   # n_layers / n_heads / head_dim asserted vs config
    revisions: list = field(default_factory=list)
    grids: dict = field(default_factory=dict)    # named subsets of revisions (development, main, shared...)

    @property
    def paths(self) -> dict:
        return FAMILIES[self.family]

    def revision(self, name: str) -> Revision:
        for r in self.revisions:
            if r.name == name:
                return r
        if name.startswith("init:"):
            return Revision(name, self.hf_id, 0, 0.0)
        raise KeyError(f"{self.key}: revision {name!r} not in YAML")

    def grid(self, name: str) -> list:
        return [self.revision(n) for n in self.grids[name]]


def _step_of(name: str) -> Optional[int]:
    import re
    m = re.search(r"step(\d+)", name)
    if m:
        return int(m.group(1))
    return None


def load_spec(key_or_path: str) -> ModelSpec:
    p = Path(key_or_path)
    if p.suffix not in (".yaml", ".yml"):
        p = CONFIG_DIR / "models" / f"{key_or_path}.yaml"
    d = yaml.safe_load(p.read_text())
    revs = []
    for r in d.pop("revisions"):
        if isinstance(r, str):
            r = {"name": r}
        name = r["name"]
        repo = r.get("repo", d["hf_id"])
        step = r.get("step", _step_of(name) if name != "main" else d.get("main_step"))
        tokens = r.get("tokens", None if step is None else step * float(d["tokens_per_step"]))
        revs.append(Revision(name, repo, step, tokens))
    d.pop("main_step", None)
    d.pop("notes", None)
    return ModelSpec(revisions=revs, **d)


def get_module(model, path: str):
    return reduce(getattr, path.split("."), model) if path else model


def resolve_arch(model, spec: ModelSpec) -> dict:
    """Assert the YAML expectations against model.config; return the concrete dims."""
    cfg = model.config
    n_heads = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", None) or n_heads
    d_model = cfg.hidden_size
    head_dim = getattr(cfg, "head_dim", None) or d_model // n_heads
    dims = dict(n_layers=cfg.num_hidden_layers, n_heads=n_heads, n_kv_heads=n_kv,
                head_dim=head_dim, d_model=d_model, vocab=cfg.vocab_size)
    for k, v in spec.expect.items():
        assert dims[k] == v, f"{spec.key}: config {k}={dims[k]} but YAML expects {v}"
    o0 = get_module(model, spec.paths["o_proj"].format(i=0))
    assert o0.in_features == n_heads * head_dim, "o_proj input is not H*hd"
    assert (o0.bias is not None) == spec.paths["o_proj_bias"], "o_proj bias mismatch"
    return dims
