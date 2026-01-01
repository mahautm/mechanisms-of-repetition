"""Atomic, compressed result files plus a _DONE.json marker per task."""
from __future__ import annotations

import gzip
import json
import os
import time
from pathlib import Path


def write_jsonl_gz(path: str | Path, rows) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    n = 0
    with gzip.open(tmp, "wt", compresslevel=6) as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def read_jsonl_gz(path: str | Path):
    with gzip.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def done_path(out_dir: str | Path) -> Path:
    return Path(out_dir) / "_DONE.json"


def is_done(out_dir: str | Path) -> bool:
    return done_path(out_dir).exists()


def mark_done(out_dir: str | Path, **info):
    p = done_path(out_dir)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(dict(finished=time.strftime("%Y-%m-%dT%H:%M:%S"), **info), indent=1))
    os.replace(tmp, p)
