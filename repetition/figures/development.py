"""Repetition over training (Fig 1, and all six models in the appendix).

Each column is a checkpoint and holds the same 1,000 prompts. Grey: the generation does not repeat. Colour: it repeats, and
the shade gives the first checkpoint (among those shown) at which that prompt repeated. Bands follow the prompts from one
checkpoint to the next (moves of 3 prompts or fewer are not drawn). Left: Natural, 32-token prompts; right: copying.
"""
from __future__ import annotations

import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as MPath

from repetition.figures.style import COPY, NAMES, PRINT, TABLES, save, step_label

PYTHIA = ["step0", "step1000", "step5000", "step7000", "step10000", "step100000", "step143000"]
CHECKPOINTS = {
    "pythia-70m": PYTHIA,
    "pythia-410m": PYTHIA,
    "pythia-1.4b": PYTHIA,
    "olmo1b-0724": ["step0-tokens0B", "step1000-tokens2B", "step5000-tokens10B", "step7000-tokens14B",
                    "step10000-tokens20B", "step100000-tokens209B", "step143000-tokens299B", "step1454000-tokens3048B"],
    "olmo2-0425-1b": ["stage1-step0-tokens0B", "stage1-step1000-tokens3B", "stage1-step5000-tokens11B",
                      "stage1-step7000-tokens15B", "stage1-step10000-tokens21B", "stage1-step100000-tokens210B",
                      "stage1-step140000-tokens294B", "stage1-step1907359-tokens4001B"],   # step 143000 was not released
    "olmo3-7b": ["stage1-step0", "stage1-step1000", "stage1-step5000", "stage1-step7000", "stage1-step10000",
                 "stage1-step100000", "stage1-step143000", "stage1-step1413814"],
}
SHADES = ["#F3E37C", "#B5D667", "#74BE67", "#45A35A", "#25874D", "#126A41", "#0A4C33", "#052E24"]    # early to late
SLOT = {0: 0, 1000: 1, 5000: 2, 7000: 3, 10000: 4, 100000: 5, 140000: 6, 143000: 6}      # any other step: slot 7, the end
SLOT_NAMES = ["step 0", "step 1K", "step 5K", "step 7K", "step 10K", "step 100K", "step 143K", "the final step"]
GREY, WIDTH = "#D0D0D0", 0.6
STYLE = {**PRINT, "axes.linewidth": 0, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
         "axes.spines.bottom": False, "xtick.bottom": False, "ytick.left": False, "savefig.pad_inches": 0.02}


def step_of(rev: str) -> int:
    return int(re.search(r"step(\d+)", rev).group(1))


def cohorts(rows: pd.DataFrame, model: str, cond: str) -> pd.DataFrame:
    """prompt x checkpoint -> -1 (does not repeat) or the index of the first shown checkpoint at which it repeated."""
    cols = CHECKPOINTS[model]
    d = rows[(rows.model == model) & (rows.cond == cond)]
    r = d.pivot(index="prompt_id", columns="revision", values="repeats")[cols].astype(bool)
    first = r.to_numpy().argmax(1)
    return pd.DataFrame({c: [f if x else -1 for f, x in zip(first, r[c])] for c in cols}, index=r.index)


def flow(ax, x1, x2, a0, a1, b0, b1, color):
    m, P = (x1 + x2) / 2, MPath
    path = P([(x1, a1), (m, a1), (m, b1), (x2, b1), (x2, b0), (m, b0), (m, a0), (x1, a0), (x1, a1)],
             [P.MOVETO, P.CURVE4, P.CURVE4, P.CURVE4, P.LINETO, P.CURVE4, P.CURVE4, P.CURVE4, P.CLOSEPOLY])
    ax.add_patch(PathPatch(path, facecolor=color, alpha=0.4, edgecolor="none", linewidth=0))
    ax.add_patch(PathPatch(path, facecolor="none", edgecolor=color, alpha=0.32, linewidth=0.15))


def panel(ax, c: pd.DataFrame, title: str, ylabel: bool, min_label: float) -> set:
    """Draws one panel; returns the colour slots used."""
    cols, n = list(c.columns), len(c)
    slot = [SLOT.get(step_of(r), 7) for r in cols]
    color = lambda k: GREY if k < 0 else SHADES[slot[k]]
    counts, span = [Counter(c[r]) for r in cols], {}
    for i, cnt in enumerate(counts):
        y = 0.0
        for k in sorted(cnt):
            h = cnt[k] / n
            ax.add_patch(Rectangle((i - WIDTH / 2, y), WIDTH, h, facecolor=color(k), alpha=0.9, edgecolor="black", linewidth=0.4))
            ax.add_patch(Rectangle((i - WIDTH / 2, y), WIDTH / 3, h, facecolor="white", alpha=0.2, edgecolor="none"))
            if k < 0 and h >= min_label:
                ax.text(i, y + h / 2, f"{h:.2f}", ha="center", va="center", fontsize=6, color="#333333")
            span[i, k] = (y, y + h)
            y += h
    for i in range(len(cols) - 1):
        moves = Counter(zip(c[cols[i]], c[cols[i + 1]]))
        for (a, b), m in moves.items():
            if m > 3:
                (a0, a1), (b0, b1) = span[i, a], span[i + 1, b]
                ma, mb, ha, hb = (a0 + a1) / 2, (b0 + b1) / 2, (a1 - a0) * m / counts[i][a], (b1 - b0) * m / counts[i + 1][b]
                flow(ax, i + WIDTH / 2, i + 1 - WIDTH / 2, ma - ha / 2, ma + ha / 2, mb - hb / 2, mb + hb / 2, color(a))
    ax.set_xlim(-0.32, len(cols) - 0.68)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(range(len(cols)), [step_label(step_of(r)) for r in cols])
    ax.tick_params(length=0, pad=2)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1.0"])
    if ylabel:
        ax.set_ylabel("Fraction of prompts")
    ax.set_title(f"{title} (n = {n})", pad=3)
    return {-1 if k < 0 else slot[k] for cnt in counts for k in cnt}


def legend(slots):
    lab = lambda s: "Non-repeating" if s < 0 else f"First repeated at {SLOT_NAMES[s]}"
    return [Patch(facecolor=GREY if s < 0 else SHADES[s], alpha=0.8, edgecolor="white", linewidth=1, label=lab(s))
            for s in sorted(slots)]


def one_model(rows: pd.DataFrame, model: str, name: str):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.45))
        used = set()
        for ax, cond, title in zip(axes, ("raw32", "icl"), ("Natural", COPY)):
            used |= panel(ax, cohorts(rows, model, cond), title, cond == "raw32", 0.05)
        h = legend(used)
        fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.075), ncol=(len(h) + 1) // 2 if len(h) > 5 else len(h),
                   frameon=False, columnspacing=1.2, handletextpad=0.5)
        fig.supxlabel("Training step (columns not to scale)", fontsize=7, y=0.075)
        fig.subplots_adjust(left=0.07, right=0.995, top=0.92, bottom=0.18, wspace=0.12)
        save(fig, name)
        plt.close(fig)


def all_models(rows: pd.DataFrame, name: str):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(CHECKPOINTS), 2, figsize=(6.3, 1.36 * len(CHECKPOINTS)))
        used = set()
        for row, model in zip(axes, CHECKPOINTS):
            for ax, cond, title in zip(row, ("raw32", "icl"), ("Natural", COPY)):
                used |= panel(ax, cohorts(rows, model, cond), f"{NAMES[model]}: {title}", cond == "raw32", 0.12)
        fig.subplots_adjust(left=0.07, right=0.995, top=0.975, bottom=0.06, wspace=0.12, hspace=0.42)
        fig.supxlabel("Training step (columns not to scale; Olmo-3-7B steps are 4.2M tokens, the others 2.1M)", fontsize=7, y=0.027)
        fig.legend(handles=legend(used), loc="upper center", bbox_to_anchor=(0.5, 0.026), ncol=4, frameon=False,
                   columnspacing=1.2, handletextpad=0.5)
        save(fig, name)
        plt.close(fig)


def main():
    rows = pd.read_parquet(TABLES / "development_rows.parquet")
    one_model(rows, "pythia-1.4b", "main/fig1_development")
    all_models(rows, "appendix/development_all_models")


if __name__ == "__main__":
    main()
