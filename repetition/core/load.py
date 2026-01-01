"""load(spec, revision): the only way models are loaded for the paper.

- The revision is always explicit; the commit sha is recorded.
- pad != eos is asserted (OLMo-2: pad 100277, eos 100257; Pythia: <|padding|> = 1, eos 0).
- No quantization, no silent fallbacks: a failed load raises.
- Synthetic inits (`init:seed{k}:{scheme}`) are built from the config of the model's first real
  revision, with repetition.core.init.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .arch import ModelSpec, Revision, resolve_arch

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def code_sha() -> str:
    try:
        root = Path(__file__).resolve().parents[2]
        sha = subprocess.check_output(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                                      text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.call(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", "repetition"],
                                stderr=subprocess.DEVNULL)
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def set_distinct_pad(tok, spec: ModelSpec):
    tok.pad_token_id = spec.pad_token_id
    assert tok.pad_token_id is not None and tok.pad_token_id != tok.eos_token_id, \
        f"{spec.key}: pad {tok.pad_token_id} must differ from eos {tok.eos_token_id}"
    tok.padding_side = "left"
    return tok


def load_tokenizer(spec: ModelSpec, rev: Revision | None = None):
    # The tokenizer is identical across revisions of a family; take it from main of hf_id.
    tok = AutoTokenizer.from_pretrained(spec.hf_id, local_files_only=_offline())
    if getattr(spec, "bos_token_id", None) is not None:   # e.g. OLMo-1B-0724: no BOS defined; use its document separator
        tok.bos_token = tok.convert_ids_to_tokens(int(spec.bos_token_id))
    return set_distinct_pad(tok, spec)


def _offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "0") == "1"


def load(spec: ModelSpec, revision: str, dtype: str | None = None, device: str | None = None):
    rev = spec.revision(revision)
    dt = DTYPES[dtype or spec.dtype]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if rev.synthetic:
        from .init import build_synthetic
        model = build_synthetic(spec, rev.name)
        sha = f"synthetic:{rev.name}"
    else:
        model = AutoModelForCausalLM.from_pretrained(
            rev.repo, revision=rev.hf_rev, dtype=dt, local_files_only=_offline())
        sha = getattr(model.config, "_commit_hash", None)
        assert sha, f"no commit sha for {rev.repo}@{rev.name}"
    if rev.synthetic:   # init in fp32 (seeded draws unchanged), then cast parameters only
        for p_ in model.parameters():
            p_.data = p_.data.to(dt)
    # never model.to(dtype): it would also cast the fp32 RoPE inv_freq buffers (wrong angles in half precision)
    model = model.to(device).eval()
    bad = [n for n, b in model.named_buffers() if n.endswith("inv_freq") and b.dtype != torch.float32]
    assert not bad, f"RoPE buffers not fp32: {bad[:3]}"
    tok = load_tokenizer(spec, rev)
    dims = resolve_arch(model, spec)
    meta = dict(model=spec.key, hf_id=rev.repo, revision=rev.name, step=rev.step, tokens=rev.tokens,
                rev_sha=sha, dtype=str(dt).replace("torch.", ""), code_sha=code_sha(), **dims)
    return model, tok, meta


def stage(spec: ModelSpec, revision: str):
    """Download one revision into the HF cache (CPU job, before the GPU jobs start)."""
    from huggingface_hub import snapshot_download
    rev = spec.revision(revision)
    # tokenizer (+ config, used by synthetic inits) always come from main of hf_id
    snapshot_download(spec.hf_id, allow_patterns=["*.json", "*.txt", "*.model"])
    if rev.synthetic:
        from .init import parse
        if parse(rev.name)[1] != "ref":
            return "synthetic"
        rev = spec.revisions[0]          # the 'ref' scheme reads per-tensor stds from the first revision
    path = snapshot_download(rev.repo, revision=rev.hf_rev,
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    if not any(Path(path).glob("*.safetensors")):  # old revisions only ship .bin
        path = snapshot_download(rev.repo, revision=rev.hf_rev, allow_patterns=["*.json", "*.bin", "*.txt"])
    return path
