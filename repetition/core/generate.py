"""Batched generation that stores what every later analysis needs.

NOTE: custom logits processors run after HF's repetition-penalty / no-repeat-ngram processors, so under
those decodings entropy/margin describe the penalised distribution (greedy and plain sampling: raw logits).

Left padding with a pad id distinct from eos; the continuation is out[:, input_width:]; it is
cut at the first eos (eos_pos recorded). A logits processor records, per step, the entropy of
the next-token distribution and the top1-top2 logit margin (ties are common at step0).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from .detect import cut_at_eos


class StepStats(LogitsProcessor):
    def __init__(self):
        self.entropy, self.margin = [], []

    def __call__(self, input_ids, scores):
        s = scores.float()
        p = torch.softmax(s, dim=-1)
        self.entropy.append(-torch.special.xlogy(p, p).sum(-1).cpu())   # finite under -inf bans
        top = torch.topk(s, 2, dim=-1).values
        self.margin.append((top[:, 0] - top[:, 1]).cpu())
        return scores


@dataclass
class Decoding:
    """Greedy unless do_sample. top_k=0 disables HF's default top-k=50."""
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    seed: int = 0

    @property
    def tag(self) -> str:
        if not self.do_sample and self.repetition_penalty == 1.0 and not self.no_repeat_ngram_size:
            return "greedy"
        parts = ["sample" if self.do_sample else "greedy"]
        if self.do_sample:
            parts += [f"T{self.temperature:g}", f"p{self.top_p:g}", f"k{self.top_k}", f"s{self.seed}"]
        if self.repetition_penalty != 1.0:
            parts.append(f"rp{self.repetition_penalty:g}")
        if self.no_repeat_ngram_size:
            parts.append(f"nr{self.no_repeat_ngram_size}")
        return "-".join(parts)

    def kwargs(self) -> dict:
        kw = dict(do_sample=self.do_sample, repetition_penalty=self.repetition_penalty,
                  no_repeat_ngram_size=self.no_repeat_ngram_size)
        if self.do_sample:
            kw.update(temperature=self.temperature, top_p=self.top_p, top_k=self.top_k)
        else:
            kw.update(temperature=None, top_p=None, top_k=None)
        return kw


def batches_by_length(lengths: list[int], batch_size: int, max_new: int, token_budget: int | None = None):
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    budget = token_budget or batch_size * (min(lengths, default=0) + max_new)
    out, cur = [], []
    for i in order:
        w = lengths[i] + max_new
        if cur and (len(cur) >= batch_size or (len(cur) + 1) * w > budget):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def _batch_seed(seed: int, idx: list[int]) -> int:
    return int(hashlib.sha1(f"{seed}:{idx[0]}:{len(idx)}".encode()).hexdigest()[:8], 16)


@torch.no_grad()
def generate(model, tok, prompts: list[list[int]], max_new_tokens: int, decoding: Decoding,
             batch_size: int = 64, token_budget: int | None = None):
    """Yields (index, dict) per prompt: gen tokens (cut at eos), eos_pos, entropy, margin."""
    dev = next(model.parameters()).device
    pad = tok.pad_token_id
    for idx in batches_by_length([len(p) for p in prompts], batch_size, max_new_tokens, token_budget):
        width = max(len(prompts[i]) for i in idx)
        ids = torch.tensor([[pad] * (width - len(prompts[i])) + prompts[i] for i in idx], device=dev)
        mask = torch.tensor([[0] * (width - len(prompts[i])) + [1] * len(prompts[i]) for i in idx], device=dev)
        torch.manual_seed(_batch_seed(decoding.seed, idx))
        stats = StepStats()
        out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                             pad_token_id=pad, eos_token_id=tok.eos_token_id,
                             logits_processor=LogitsProcessorList([stats]), **decoding.kwargs())
        gen = out[:, width:].cpu()
        ent = torch.stack(stats.entropy, 1) if stats.entropy else torch.zeros(len(idx), 0)
        mar = torch.stack(stats.margin, 1) if stats.margin else torch.zeros(len(idx), 0)
        for j, i in enumerate(idx):
            toks, eos_pos = cut_at_eos(gen[j].tolist(), tok.eos_token_id)
            k = len(toks)
            yield i, dict(gen=toks, eos_pos=eos_pos, batch_n=len(idx),
                          entropy=[round(x, 3) for x in ent[j, :k].tolist()],
                          margin=[round(x, 3) for x in mar[j, :k].tolist()])


@torch.no_grad()
def score_prompts(model, tok, prompts: list[list[int]], batch_size: int = 64):
    """Teacher-forced pass over the prompt: per position t>=1, log p(prompt[t] | prompt[:t]) and the entropy
    of the next-token distribution. Gives prompt perplexity / initial entropy and the
    in-prompt copy region for ICL (entropy over the second copy)."""
    dev = next(model.parameters()).device
    pad = tok.pad_token_id
    for idx in batches_by_length([len(p) for p in prompts], batch_size, 0):
        width = max(len(prompts[i]) for i in idx)
        ids = torch.tensor([[pad] * (width - len(prompts[i])) + prompts[i] for i in idx], device=dev)
        mask = torch.tensor([[0] * (width - len(prompts[i])) + [1] * len(prompts[i]) for i in idx], device=dev)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        logits = model(input_ids=ids, attention_mask=mask, position_ids=pos).logits.float()
        logp = torch.log_softmax(logits[:, :-1], -1)
        tgt = logp.gather(-1, ids[:, 1:, None])[..., 0]
        ent = -torch.special.xlogy(logp.exp(), logp.exp()).sum(-1)
        for j, i in enumerate(idx):
            L = len(prompts[i])
            yield i, dict(prompt_logp=[round(x, 3) for x in tgt[j, width - L:].tolist()],
                          prompt_entropy=[round(x, 3) for x in ent[j, width - L:].tolist()])
