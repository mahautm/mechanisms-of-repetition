"""Teacher-forced scores of every token of a repetition: how likely is the model to stay on its loop, token by token?

  python -m repetition.token_scores run MODEL [--limit K]    (GPU) -> tables/token_scores/{MODEL}.parquet + _checks.json

Analysis: repetition/token_stats.py.
pos = 0 at the first generated token (negative inside the ICL prompt). copies_before = complete copies before the token's own
copy; offset = place in the cycle. n_prev = how often this token already followed the previous token inside the loop text.
q50 / q90 use Hugging Face's own TopPLogitsWarper; q100 = p_tok. rp_top = the token stays the argmax under HF's repetition
penalty 1.2 applied to everything before it (as in generate).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter

import numpy as np
import pandas as pd

from repetition.collect import _prompts, _tok_pool, loop_is_prompt
from repetition.core.detect import describe_loop, paper_repeats
from repetition.core.io import read_jsonl_gz
from repetition.run_sweep import DATA

OUT = DATA / "tables" / "token_scores"
SRC = {"pythia-1.4b": ("decoding", "step143000"), "olmo2-0425-1b": ("decoding", "stage1-step1907359-tokens4001B"),
       "olmo1b-0724": ("decoding", "main"), "pythia-70m": ("main", "step143000")}
GEN, C0, AHEAD = 256, 4, 64
TYPES = ["newline", "punct", "number", "function", "content", "other"]
_UNIT = re.compile(r"[^\W_]+(?:['’][^\W\d_]+)*", re.UNICODE)


def word_type(w: str) -> str:
    from repetition.attention import FUNCTION_WORDS
    w = w.lower().replace("’", "'")
    if any(c.isdigit() for c in w) and not any(c.isalpha() for c in w):
        return "number"
    if w in FUNCTION_WORDS or w in ("can't", "won't", "shan't", "ain't", "let's"):
        return "function"
    if "'" in w and (w.split("'")[0] in FUNCTION_WORDS or (w.endswith("n't") and w[:-3] in FUNCTION_WORDS)):
        return "function"
    return "content"


def token_types(ids, piece, breaks=()) -> tuple[list, list]:
    """(type, word_start) per token; piece(id) -> bytes. The type belongs to the word that holds the token's first
    non-space character; a token with a line break is 'newline'; whitespace, specials and cut characters are 'other'. No word crosses a position in `breaks` (ICL copies are
    glued without a space: "energy" + "Nano...")."""
    raw = [piece(i) for i in ids]
    text, start = "", []
    breaks = set(breaks)
    for i, b in enumerate(raw):                                      # tokens that are not valid UTF-8 alone become one placeholder
        try:
            s = b.decode("utf-8") if b is not None else "\ufffd"
        except UnicodeDecodeError:
            s = "\ufffd"
        if i in breaks:
            text += "\x00"
        start.append((len(text), s))
        text += s
    unit = {}
    for m in _UNIT.finditer(text):
        t = word_type(m.group())
        for k in range(m.start(), m.end()):
            unit[k] = (t, m.start())
    ty, ws = [], []
    for a, s in start:
        k = a + len(s) - len(s.lstrip())
        if "\n" in s or "\r" in s:
            t, w = "newline", True
        elif not s.strip() or "\ufffd" in s:
            t, w = "other", True
        elif k in unit:
            t, w = unit[k][0], unit[k][1] == k
        else:
            t, w = "punct", True
        ty.append(t)
        ws.append(w)
    return ty, ws


def byte_pieces(tok):
    """id -> bytes for the GPT-2 style byte-level tokenizers used here."""
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
    inv = {c: b for b, c in bytes_to_unicode().items()}
    special = set(tok.all_special_ids)

    def piece(i):
        if i in special:
            return None
        t = tok.convert_ids_to_tokens(int(i))
        if all(c in inv for c in t):
            return bytes(inv[c] for c in t)
        return t.encode()                              # added tokens (e.g. runs of spaces) are stored as plain text
    return piece


def layout(ids: list, loop_start: int, cyc: list) -> dict:
    """copies_before, offset and n_prev for every position of ids from loop_start on (-1 before the loop)."""
    n, p = len(ids), len(cyc)
    cb, off, npt = np.full(n, -1), np.full(n, -1), np.full(n, -1)
    seen = Counter()
    for t in range(loop_start, n):
        cb[t], off[t] = divmod(t - loop_start, p)
        if t > loop_start:
            npt[t] = seen[(ids[t - 1], ids[t])]
            seen[(ids[t - 1], ids[t])] += 1
        else:
            npt[t] = 0
    return dict(copies_before=cb, offset=off, n_prev=npt)


def stored(model: str, dec: str = "greedy"):
    exp, rev = SRC[model]
    return next((DATA / "results" / "behavior" / exp / model / rev).glob(f"float32-L256-*/{dec}/rows.jsonl.gz"))


def sequences(model: str, n: int = 1000):
    from repetition.core.prompts import condition_ids
    f = stored(model)
    parts = f.parents[1].name.split("-")
    pool, N0 = next(p for p in parts if p.startswith("mp")), int(parts[2][1:])
    tok, pl = _tok_pool(model, pool, N0)
    P, raw = _prompts(model, pool, N0), dict(zip(map(int, pl.prompt_id), condition_ids(tok, pl, "raw64")))
    keep = {int(p) for p in pl.prompt_id[:n]}
    out = []
    for r in read_jsonl_gz(f):
        pid = int(r["prompt_id"])
        if pid not in keep or r["cond"] not in ("raw64", "icl"):
            continue
        g, loops = list(r["gen"]), bool(paper_repeats(r["gen"]))
        per, on, _, cyc = describe_loop(g) if g else (0, -1, 0, None)
        if r["cond"] == "icl":
            p = list(P[pid])
            ids = np.resize(p, 2 * len(p) + GEN).tolist()
            out.append(dict(prompt_id=pid, cond="icl", ids=ids, prompt_len=2 * len(p), loop_start=0, cycle=p, forced_from=0,
                            copied=loops and loop_is_prompt(cyc, p), first_scored=1))
        elif loops:
            c = list(cyc)
            need = on + C0 * per + max(AHEAD, 2 * per)
            g2 = g + [c[(len(g) + i - on) % per] for i in range(max(0, need - len(g)))]
            pr = list(raw[pid])
            out.append(dict(prompt_id=pid, cond="raw64", ids=pr + g2, prompt_len=len(pr), loop_start=len(pr) + on, cycle=c,
                            forced_from=len(g), copied=True, first_scored=len(pr)))
    return tok, out, raw, P, keep


def score_batch(model, ids_list, pad: int, dev):
    """Per sequence: dict of arrays for positions 1..n-1 (predicting token t from tokens < t)."""
    import torch
    from transformers import TopPLogitsWarper
    warp = {q: TopPLogitsWarper(q / 100) for q in (50, 90)}
    w = max(map(len, ids_list))
    ids = torch.tensor([[pad] * (w - len(x)) + x for x in ids_list], device=dev)
    mask = torch.tensor([[0] * (w - len(x)) + [1] * len(x) for x in ids_list], device=dev)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    logits = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
    for j, x in enumerate(ids_list):
        n = len(x)
        s, y = logits[j, w - n:-1].float(), ids[j, w - n + 1:]
        lp = torch.log_softmax(s, -1)
        top = s.max(-1)
        first = torch.full((s.shape[-1],), n, device=dev)
        first.scatter_reduce_(0, ids[j, w - n:], torch.arange(n, device=dev), "amin")
        seen = first[None, :] < torch.arange(1, n, device=dev)[:, None]
        pen = torch.where(seen, torch.where(s > 0, s / 1.2, s * 1.2), s)
        r = dict(entropy=-torch.special.xlogy(lp.exp(), lp.exp()).sum(-1), p_tok=lp.gather(-1, y[:, None])[:, 0].exp(),
                 is_top=top.indices == y, gap=top.values - s.gather(-1, y[:, None])[:, 0], rp_top=pen.argmax(-1) == y)
        for q, f in warp.items():
            r[f"q{q}"] = torch.softmax(f(None, s), -1).gather(-1, y[:, None])[:, 0]
        yield {k: v.cpu().numpy() for k, v in r.items()}


def batches(lengths, budget: int):
    order, cur = sorted(range(len(lengths)), key=lambda i: lengths[i]), []
    for i in order:
        if cur and (len(cur) + 1) * lengths[i] > budget:
            yield cur
            cur = []
        cur.append(i)
    if cur:
        yield cur


def run(model_key: str, limit: int = 0, budget: int = 5000, n_check: int = 100):
    import torch
    from repetition.core.arch import load_spec
    from repetition.core.load import load
    rev = SRC[model_key][1]
    tok, seqs, raw, P, keep = sequences(model_key)
    if limit:
        seqs = seqs[:limit] + seqs[-limit:]
    model, tk, _ = load(load_spec(model_key), rev, "float32")
    dev, pad, piece = next(model.parameters()).device, tk.pad_token_id, byte_pieces(tok)
    OUT.mkdir(parents=True, exist_ok=True)
    cols, done = [], 0
    with torch.no_grad():
        for b in batches([len(s["ids"]) for s in seqs], budget):
            for i, r in zip(b, score_batch(model, [seqs[i]["ids"] for i in b], pad, dev)):
                s = seqs[i]
                ty, ws = token_types(s["ids"], piece, range(0, len(s["ids"]), len(s["cycle"])) if s["cond"] == "icl" else ())
                a = s["first_scored"]
                lay = layout(s["ids"], s["loop_start"], s["cycle"])
                k = np.arange(a, len(s["ids"]))
                cols.append(pd.DataFrame(dict(prompt_id=s["prompt_id"], cond=s["cond"], copied=s["copied"], pos=k - s["prompt_len"],
                                              forced=(k - s["prompt_len"]) >= s["forced_from"], cycle_len=len(s["cycle"]),
                                              token_id=np.array(s["ids"])[k], token_type=np.array(ty)[k], word_start=np.array(ws)[k],
                                              **{c: v[k] for c, v in lay.items()}, **{c: v[k - 1] for c, v in r.items()})))
                done += 1
            print(f"{done}/{len(seqs)}", flush=True)
        # check: every stored sampled token must be inside the nucleus it was drawn from
        chk = {}
        for arm, q in (("p0.5", "q50"), ("p0.9", "q90")) if SRC[model_key][0] == "decoding" else ():
            R = [r for r in read_jsonl_gz(stored(model_key, f"sample-T1-{arm}-k0-s0")) if r["cond"] in ("raw64", "icl") and r["gen"]]
            R = [r for c in ("raw64", "icl") for r in [x for x in R if x["cond"] == c][: (limit or n_check)]]
            full = [(list(raw[int(r["prompt_id"])]) if r["cond"] == "raw64" else list(P[int(r["prompt_id"])]) * 2) for r in R]
            z, m = [], 0
            for b in batches([len(p) + len(r["gen"]) for p, r in zip(full, R)], budget):
                for i, x in zip(b, score_batch(model, [full[i] + list(R[i]["gen"]) for i in b], pad, dev)):
                    v = x[q][len(full[i]) - 1:]
                    m += len(v)
                    z += [dict(prompt_id=int(R[i]["prompt_id"]), cond=R[i]["cond"], pos=int(t), p_tok=float(x["p_tok"][len(full[i]) - 1 + t]))
                          for t in np.flatnonzero(v == 0)]
            chk[arm] = dict(tokens=m, outside=len(z), examples=z[:20])
    d = pd.concat(cols, ignore_index=True).assign(model=model_key, revision=rev)
    for c in ("entropy", "p_tok", "gap", "q50", "q90"):
        d[c] = d[c].astype("float32")
    tag = ".partial" if limit else ""
    d.to_parquet(OUT / f"{model_key}{tag}.parquet", compression="zstd", index=False)
    (OUT / f"{model_key}{tag}_checks.json").write_text(json.dumps(chk, indent=1))
    print({k: (v["outside"], v["tokens"]) for k, v in chk.items()}, flush=True)
    print(f"task {model_key} done: {len(seqs)} sequences, {len(d)} tokens", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("models", nargs="+")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    for m in a.models:
        run(m, a.limit)
