"""Repetition detectors. All run on generated tokens only (prompt excluded, cut at EOS).

repeats: the paper's criterion, detect_cycles:
  a trailing cycle of size >= 2 with >= 2 full copies reaching the end of the generation
  (so a run of one token needs >= 4 tokens; a trailing "the the" does not count).

describe_loop: describes the loop the generation ends in, for onset / period / copies analyses:
  for every period p, the repeating tail is extended back while t[k] == t[k + p]; among periods whose tail
  holds >= 2 full copies, the one whose tail starts earliest wins (ties -> smallest p). Multiples of the
  true period tie on onset, so the true period is reported; a short sub-period at the very end (e.g. a
  doubled token closing a period-6 loop) no longer hides the real loop.

detect_single: any immediately repeated span of length 5..50 anywhere (secondary flag).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Sequence



def detect_cycles(tokens, return_index=False, pad_token_id=None):
    # Only detect cycles that repeat until the end of the sequence.
    # Cycles do not have to fit perfectly; partial cycles at the start are allowed.
    cycle_min_length = 2
    cycle_max_length = 500
    cycle = None
    cycle_size = 0
    cycle_count = 0
    cycle_start_index = -1

    # Convert to list if it's a tensor
    if hasattr(tokens, 'tolist'):
        tokens = tokens.tolist()

    n = len(tokens)
    # Start from the smallest allowed cycle size and increase
    for size in range(cycle_min_length, min(cycle_max_length, n // 2) + 1):
        # Take the last 'size' tokens as the candidate cycle
        candidate = tokens[-size:]  # Already a list, no need for .tolist()
        if pad_token_id is not None:
            # check if the candidate contains only pad tokens
            if all(token == pad_token_id for token in candidate):
                continue
        # Initialize count of consecutive cycles found at the end
        count = 0
        # Start checking from the end, moving backwards in steps of 'size'
        i = n - size
        while i >= 0 and tokens[i:i+size] == candidate:  # Direct list comparison
            count += 1
            i -= size
        # If the candidate repeats more than once until the end, we found a cycle
        # NOTE: Do NOT treat a single whole-sequence match as a cycle — require
        # at least two repetitions to avoid false positives for outputs that
        # are only a single instance of the candidate.
        if count > 1:
            cycle = candidate
            cycle_size = size
            cycle_count = count
            # The index where the first full cycle starts (may leave a partial at the start)
            cycle_start_index = i + size
            break

    if return_index:
        return cycle, cycle_size, cycle_count, cycle_start_index
    return cycle, cycle_size, cycle_count


@dataclass
class Loop:
    repeats: bool          # paper criterion (detect_cycles)
    period: int = 0        # describe_loop period (0 if no loop with >= 2 copies)
    onset: int = -1        # start of the repeating tail in the generation
    n_copies: float = 0.0  # (len - onset) / period
    cycle: Optional[list] = None

    def row(self) -> dict:
        d = asdict(self)
        d.pop("cycle")
        return d


def paper_repeats(tokens: Sequence[int]) -> bool:
    cyc, size, count = detect_cycles(list(tokens))
    return cyc is not None and count > 1


def describe_loop(tokens: Sequence[int], max_period: int = 500, min_copies: int = 2):
    t = list(tokens)
    n = len(t)
    best = None   # (onset, p)
    for p in range(1, min(max_period, n // min_copies) + 1):
        k = n - p - 1
        while k >= 0 and t[k] == t[k + p]:
            k -= 1
        onset = k + 1
        if n - onset >= min_copies * p and (best is None or onset < best[0]):
            best = (onset, p)
    if best is None:
        return 0, -1, 0.0, None
    onset, p = best
    return p, onset, (n - onset) / p, t[onset:onset + p]


def detect(tokens: Sequence[int]) -> Loop:
    p, onset, copies, cyc = describe_loop(tokens)
    return Loop(paper_repeats(tokens), p, onset, copies, cyc)


def detect_single(tokens: Sequence[int], min_len: int = 5, max_len: int = 50) -> dict:
    t = list(tokens)
    n = len(t)
    for L in range(min_len, min(max_len, n // 2) + 1):
        for i in range(0, n - 2 * L + 1):
            if t[i:i + L] == t[i + L:i + 2 * L]:
                return {"single": True, "single_len": L, "single_pos": i}
    return {"single": False, "single_len": 0, "single_pos": -1}


def cut_at_eos(tokens: Sequence[int], eos_id: Optional[int]) -> tuple[list, int]:
    t = list(tokens)
    if eos_id is not None and eos_id in t:
        k = t.index(eos_id)
        return t[:k], k
    return t, -1
