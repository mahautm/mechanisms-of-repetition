"""Entropy of the next-token distribution inside repetitions (Fig 5) and over training (appendix). Entropy is in nats.

Boxes (Fig 5 and appendix): entropy at the first token of the next copy, by the number of copies already in the context;
quartiles, median, whiskers 1.5 IQR. Natural: looping generations (64-token prompts); copying: prompts the model copies at that
checkpoint. The same prompts at every number of copies. Copying has no value at 0 copies.
Training: mean entropy over generated tokens; line = mean over prompts, band = 95% bootstrap interval. Loops are averaged from
their second copy onward (a copy of the prompt repeats from its first token), other generations over their full length.
Reads entropy_boxes.parquet and entropy_training.parquet (repetition.entropy, repetition.tables).
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from repetition.figures.style import COPY, FINAL, ICL, NAMES, NAT, PRINT, TABLES, save, step_label

NONE = "#95a5a6"
Q = [f"b{i}" for i in range(5)]
MIN_COPIED = 50


def load(model: str) -> pd.DataFrame:
    """One row per prompt and condition. Checkpoints with fewer than MIN_COPIED copied prompts have no copying rows."""
    d = pd.read_parquet(TABLES / "entropy_boxes.parquet")
    d = d[(d.model == model) & ((d.cond == "raw64") | d.copied)]
    n = d[d.cond == "icl"].groupby("revision").size()
    return d[(d.cond != "icl") | d.revision.isin(n[n >= MIN_COPIED].index)]


def boxes(ax, d: pd.DataFrame, title: str, short: bool = False):
    kw = dict(widths=0.34, patch_artist=True, whis=1.5, manage_ticks=False,
              medianprops=dict(color="#222", lw=0.9), whiskerprops=dict(lw=0.6, color="#444"),
              capprops=dict(lw=0.6, color="#444"),
              flierprops=dict(marker="o", ms=1.1, mfc="#777", mec="none", alpha=0.35))
    n = {}
    for cond, off, col in (("raw64", -0.19, NAT), ("icl", 0.19, ICL)):
        x = d[d.cond == cond]
        n[cond] = len(x)
        for i, q in enumerate(Q):
            v = x[q].dropna()
            if len(v):
                ax.boxplot([v], positions=[i + off], boxprops=dict(facecolor=col, edgecolor="#444", lw=0.6), **kw)
    ax.set_xticks(range(5))
    ax.set_xlim(-0.5, 4.5)
    ax.set_title(title + "\n" + (f"Natural {n['raw64']}, copying {n['icl']}" if short else
                                f"Natural n={n['raw64']}, copying n" + (f"={n['icl']}" if n['icl'] else "<50")),
                 fontsize=6.8 if short else None)
    ax.grid(True, axis="y", alpha=0.3, ls="--", lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def _legend(fig, y):
    fig.legend(handles=[Patch(fc=NAT, ec="#444", lw=0.6, label="Natural"), Patch(fc=ICL, ec="#444", lw=0.6, label=COPY)],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, y))


XL = "Copies already in the context"


def one_model(model: str, name: str):
    d = load(model)
    with plt.rc_context(PRINT):
        fig, ax = plt.subplots(figsize=(3.1, 2.1))
        boxes(ax, d[d.step == FINAL[model]], f"{NAMES[model]}, step {step_label(FINAL[model])} (final)")
        ax.set_xlabel(XL)
        ax.set_ylabel("Entropy")
        ax.legend(handles=[Patch(fc=NAT, ec="#444", lw=0.6, label="Natural"), Patch(fc=ICL, ec="#444", lw=0.6, label=COPY)],
                  frameon=False, loc="upper right")
        save(fig, name)
        plt.close(fig)


def several_models(models, name: str):
    with plt.rc_context(PRINT):
        fig, axes = plt.subplots(1, len(models), figsize=(6.3, 1.95), sharey=True)
        for ax, m in zip(axes, models):
            d = load(m)
            boxes(ax, d[d.step == FINAL[m]], NAMES[m], short=True)
        axes[0].set_ylabel("Entropy")
        fig.supxlabel(XL, fontsize=7, y=0.03)
        fig.subplots_adjust(left=0.07, right=0.99, top=0.84, bottom=0.2, wspace=0.08)
        _legend(fig, -0.09)
        save(fig, name)
        plt.close(fig)


def by_checkpoint(model: str, steps, name: str):
    d = load(model)
    with plt.rc_context(PRINT):
        r = int(np.ceil(len(steps) / 3))
        fig, axes = plt.subplots(r, 3, figsize=(6.3, 1.75 * r + 0.3), sharex=True, sharey=True, squeeze=False)
        for ax, s in zip(axes.flat, steps):
            boxes(ax, d[d.step == s], f"step {step_label(s)}")
        for k in range(len(steps), axes.size):              # empty cell: the panel above it carries the tick labels
            axes.flat[k].axis("off")
            axes.flat[k - 3].tick_params(labelbottom=True)
        for ax in axes[:, 0]:
            ax.set_ylabel("Entropy")
        one = r == 1                                    # a single row needs more room below, as a share of its height
        fig.supxlabel(XL, fontsize=7, y=0.04 if one else 0.02)
        fig.subplots_adjust(left=0.07, right=0.99, top=0.85 if one else 0.92, bottom=0.2 if one else 0.12, wspace=0.08, hspace=0.38)
        _legend(fig, -0.09 if one else -0.05)
        save(fig, name)
        plt.close(fig)


def training(models, name: str):
    t = pd.read_parquet(TABLES / "entropy_training.parquet")
    t = t[(t.q == np.where(t.group == "no loop", "mean_all", "mean_rep")) & (t.n >= 20)]
    series = [("raw64", "repeats", NAT, "-", "o", "Natural, loop"),
              ("raw64", "no loop", NONE, "-", "s", "Natural, no loop"),
              ("icl", "repeats", ICL, "-", "o", "Copying prompt, copied"),
              ("icl", "other loop", ICL, (0, (3, 2)), "^", "Copying prompt, other loop")]
    with plt.rc_context(PRINT):
        fig, axes = plt.subplots(1, len(models), figsize=(6.3, 1.9), sharey=True)
        for ax, m in zip(axes, models):
            for c, g, col, ls, mk, _ in series:
                x = t[(t.model == m) & (t.cond == c) & (t.group == g)].set_index("step")
                x = x.reindex(sorted(t[t.model == m].step.unique())).reset_index()      # gaps where n < 20
                xs = np.where(x.step == 0, 0.7, x.step)
                ax.fill_between(xs, x.lo, x.hi, color=col, alpha=0.2, lw=0)
                ax.plot(xs, x["mean"], color=col, ls=ls, marker=mk, ms=2.2, lw=1)
            ax.set_xscale("log")
            hi = 5 if FINAL[m] < 10 ** 6 else 6
            ax.set_xticks([0.7, 10, 1000, 10 ** hi], ["0", "10", "1K", "100K" if hi == 5 else "1M"])
            ax.minorticks_off()
            ax.set_title(NAMES[m])
            ax.grid(True, axis="y", alpha=0.3, ls="--", lw=0.5)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Entropy (log scale)")
        axes[0].set_yscale("log")
        axes[0].set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
        axes[0].minorticks_off()
        fig.supxlabel("Training step (log scale)", fontsize=7, y=0.03)
        fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.21, wspace=0.08)
        fig.legend(handles=[Line2D([0], [0], color=c, ls=ls, marker=mk, ms=2.5, lw=1, label=l)
                            for _, _, c, ls, mk, l in series], loc="lower center", ncol=4, frameon=False,
                   bbox_to_anchor=(0.5, -0.09))
        save(fig, name)
        plt.close(fig)


MODELS = ["pythia-1.4b", "olmo2-0425-1b", "olmo1b-0724", "pythia-70m"]
STEPS = {"pythia-1.4b": [1000, 2000, 5000, 10000, 143000], "olmo2-0425-1b": [2000, 5000, 10000, 36000, 1907359],
         "olmo1b-0724": [5000, 36000, 1454000], "pythia-70m": [1000, 5000, 10000, 143000]}


def main():
    one_model("pythia-1.4b", "main/fig5_entropy_copies")
    several_models(MODELS, "appendix/entropy_four_models")
    training(MODELS, "appendix/entropy_training")
    for m in MODELS:
        by_checkpoint(m, STEPS[m], f"appendix/entropy_checkpoints_{m}")


if __name__ == "__main__":
    main()
