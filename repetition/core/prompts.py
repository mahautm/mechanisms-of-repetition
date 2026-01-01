"""Fixed MiniPile prompt pool, shared by every model and checkpoint.

The pool is built once (build_pool) and stored as parquet: one row per source document with
`text32` and `text64`, cut near 32 / 64 GPT-NeoX tokens and snapped back to a word boundary. The
same strings are used for every model; each model tokenizes them itself.

Conditions (built per model from the stored strings, token level):
  raw32  : text32                       (Natural, 32 tokens)
  raw64  : ids(text64)[:2*len(ids(text32))]  (paired Natural, exactly length-matched to icl per model)
  icl    : ids(text32) + ids(text32)    ("Copying" in the paper: the prompt is given twice)
  raw64_nonl / icl_nonl : the same prompts with newlines removed (newline intervention), paired with
                          raw64 / icl by prompt_id and exactly token-length-matched to them. See strip_newlines and
                          the sidecar built by build_nonl_pool (prompts/<pool>_nonl.parquet, column text_nonl =
                          strip_newlines(source document[:4000])[:NONL_CHARS]); load_pool merges it when present.
    raw64_nonl : ids(text_nonl)[:len(raw64 ids)]
    icl_nonl   : H + H with H = ids(text_nonl)[:len(ids(text32))]   (H = icl_half_ids(..., "icl_nonl"))
    Removing newline tokens frees positions; they are refilled with the document's next (newline-free) tokens, so
    lengths match the paired condition token for token, and the text is the same document read without newlines.
    A prompt whose window had no newline gets the identical ids; `nonl_changed` flags prompts that really changed.
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import pandas as pd

NEOX = "EleutherAI/pythia-70m"
CONDITIONS = ("raw32", "raw64", "icl", "raw64_nonl", "icl_nonl")
NONL = {"raw64_nonl": "raw64", "icl_nonl": "icl"}     # newline-free condition -> its paired original
NONL_CHARS = 2000                                     # newline-free document prefix kept in the sidecar
_NL_RUN = re.compile(r"[ \t]*[\r\n\x0b\x0c\x85\u2028\u2029]+\s*")


def strip_newlines(text: str) -> str:
    """Every run of line breaks (with the blanks around it) -> one space; a leading run is dropped."""
    out = _NL_RUN.sub(" ", text)
    if text[:1] and text[:1] in "\r\n\x0b\x0c\x85\u2028\u2029" and out.startswith(" "):
        out = out[1:]
    return out


def nonl_path(pool_path: str | Path) -> Path:
    p = Path(pool_path)
    return p.with_name(p.stem + "_nonl.parquet")


def build_nonl_pool(pool_path: str | Path, n: int | None = None, dataset: str = "JeanKaddour/minipile",
                    split: str = "train") -> pd.DataFrame:
    """Sidecar for the newline-free conditions: prompt_id -> text_nonl (newline-free source document prefix).
    Uses the same document slice as build_pool (text[:4000]); prompt_id is the row index in the dataset."""
    from datasets import load_dataset
    pool = pd.read_parquet(pool_path, columns=["prompt_id", "text32", "text64"])
    if n is not None:
        pool = pool.iloc[:n]
    ds = load_dataset(dataset, split=split)
    rows = []
    for pid, t32, t64 in zip(pool.prompt_id, pool.text32, pool.text64):
        doc = ds[int(pid)]["text"][:4000]
        assert doc.startswith(t64), f"prompt {pid}: pool text64 is not a prefix of its source document"
        rows.append(dict(prompt_id=int(pid), text_nonl=strip_newlines(doc)[:NONL_CHARS],
                         has_newline32=any(c in t32 for c in "\r\n"), has_newline64=any(c in t64 for c in "\r\n")))
    df = pd.DataFrame(rows)
    df.to_parquet(nonl_path(pool_path), compression="zstd")
    return df


def _cut(text: str, offsets, k: int):
    """Cut text after token k (char offset), then back to the last whitespace."""
    if len(offsets) < k:
        return None
    end = offsets[k - 1][1]
    cut = text[:end]
    nxt = text[end:end + 1]
    if nxt and not nxt.isspace():          # mid-word: snap back
        ws = max(cut.rfind(" "), cut.rfind("\n"))
        if ws <= 0:
            return None
        cut = cut[:ws]
    return cut.rstrip()


def build_pool(out: str | Path, n: int = 20000, seed: int = 42, dataset: str = "JeanKaddour/minipile",
               split: str = "train") -> pd.DataFrame:
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(NEOX)
    ds = load_dataset(dataset, split=split)
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    rows = []
    for i in idx:
        text = ds[i]["text"]
        if not isinstance(text, str) or len(text.split()) <= 8:
            continue
        enc = tok(text[:4000], add_special_tokens=False, return_offsets_mapping=True)
        t32, t64 = _cut(text, enc["offset_mapping"], 32), _cut(text, enc["offset_mapping"], 64)
        if not t32 or not t64 or len(t32) >= len(t64):
            continue
        rows.append(dict(prompt_id=i, text32=t32, text64=t64))
        if len(rows) >= n:
            break
    df = pd.DataFrame(rows)
    df["pool_rank"] = range(len(df))   # order in the shuffled pool; take the first N
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, compression="zstd")
    return df


def load_pool(path: str | Path, n: int, offset: int = 0) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df.iloc[offset:offset + n].reset_index(drop=True)
    side = nonl_path(path)
    if side.exists() and "text_nonl" not in df:          # newline-free sidecar (build_nonl_pool), merged by prompt_id
        nl = pd.read_parquet(side, columns=["prompt_id", "text_nonl"]).set_index("prompt_id").text_nonl
        df["text_nonl"] = df.prompt_id.map(nl)
    return df


def icl_half_ids(tok, pool: pd.DataFrame, cond: str = "icl") -> list[list[int]]:
    """The block P that icl / icl_nonl tile twice (no BOS); the ICL criterion compares the loop with it."""
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    if cond == "icl":
        return [enc(s) for s in pool.text32]
    if cond == "icl_nonl":
        _need_nonl(pool)
        return [enc(t)[:len(enc(s32))] for s32, t in zip(pool.text32, pool.text_nonl)]
    raise ValueError(cond)


def _need_nonl(pool: pd.DataFrame):
    if "text_nonl" not in pool or pool.text_nonl.isna().any():
        raise ValueError("newline-free conditions need the sidecar prompts/<pool>_nonl.parquet covering these "
                         "prompts (repetition.core.prompts.build_nonl_pool)")


def condition_ids(tok, pool: pd.DataFrame, cond: str, add_bos: bool = False) -> list[list[int]]:
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    bos = [tok.bos_token_id] if add_bos and tok.bos_token_id is not None else []
    if cond == "raw32":
        return [bos + enc(s) for s in pool.text32]
    if cond == "raw64":   # token-level length match with icl, per model: ids(text64)[:2 * len(ids(text32))]
        return [bos + enc(s64)[:2 * len(enc(s32))] for s32, s64 in zip(pool.text32, pool.text64)]
    if cond == "icl":
        return [bos + enc(s) + enc(s) for s in pool.text32]
    if cond == "raw64_nonl":   # same length as raw64, token for token
        _need_nonl(pool)
        return [bos + enc(t)[:len(enc(s64)[:2 * len(enc(s32))])]
                for s32, s64, t in zip(pool.text32, pool.text64, pool.text_nonl)]
    if cond == "icl_nonl":     # same length as icl: H + H, |H| = |ids(text32)|
        return [bos + h + h for h in icl_half_ids(tok, pool, "icl_nonl")]
    raise ValueError(cond)


def main():
    """python -m repetition.core.prompts -> $REPETITION_DATA/prompts/minipile_pool.parquet and its newline-free sidecar"""
    from repetition.run_sweep import DATA
    out = DATA / "prompts" / "minipile_pool.parquet"
    if not out.exists():
        build_pool(out)
    if not nonl_path(out).exists():
        build_nonl_pool(out)
    print(f"{len(pd.read_parquet(out))} prompts in {out}")


if __name__ == "__main__":
    main()
