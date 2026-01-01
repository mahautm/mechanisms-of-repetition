"""Effect of removing each attention head on Natural repetition and on copying (Fig 2; one model per figure in the appendix).

(a) One point per head at the final checkpoint: change of the contrast C when the head is removed, Natural (x) against copying
    (y). Negative = the head supports repetition. Coloured points have an effect (q < .05 and |mean| >= 0.1), diamonds an
    effect of the same sign in both conditions. Black outline = labelled head. Heads with opposite effects are not drawn.
(b) Number of heads with an effect at every tested checkpoint; stripes = the head suppresses repetition; a dagger = copying
    not tested, because the model copies fewer than 50 prompts there.
Reads head_effects.parquet (repetition.head_effects).
"""
from __future__ import annotations

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from repetition.figures.style import BOTH, FINAL, ICL, NAMES, NAT, PRINT, TABLES, save, step_label

LIGHT, SHARED_EDGE = "#d0d0d0", "#4a235a"
CAT_COLORS = {"shared": BOTH, "natural": NAT, "icl": ICL}
CAT_LABELS = {"shared": "Both conditions, same sign", "natural": "Mainly Natural", "icl": "Mainly copying"}


def _sign_of(r) -> float:
    """Sign of the head's effect for the support/suppress split; NaN for opposite-sign heads (they have none)."""
    if r.category == "natural":
        return r.mean_natural
    if r.category == "icl":
        return r.mean_icl
    if r.category == "shared":
        return r.mean_icl
    return np.nan


def _scatter_legend():
    h = [Line2D([0], [0], marker="D", ls="", markersize=3.8, markerfacecolor=BOTH, markeredgecolor=SHARED_EDGE,
                markeredgewidth=0.5, label=CAT_LABELS["shared"])]
    h += [Line2D([0], [0], marker="o", ls="", markersize=4.5, markerfacecolor=CAT_COLORS[c], markeredgecolor="white",
                 markeredgewidth=0.5, label=CAT_LABELS[c]) for c in ["natural", "icl"]]
    h += [Patch(color="#f3f3f3", label="|ΔC| < 0.1"),
          Line2D([0], [0], ls=(0, (3, 2)), color="#888", lw=0.6, label="Equal effect")]
    return h


def story_heads(p: pd.DataFrame) -> list:
    """About five heads worth naming: strongest shared supporter and suppressor, the largest mainly-Natural head,
    the largest mainly-ICL suppressor and supporter."""
    picks = []
    sh = p[p.category == "shared"]
    if len(sh):
        picks += [sh.loc[(sh.mean_natural + sh.mean_icl).idxmin()], sh.loc[(sh.mean_natural + sh.mean_icl).idxmax()]]
    na = p[p.category == "natural"]
    if len(na):
        picks.append(na.loc[na.mean_natural.abs().idxmax()])
    ic = p[p.category == "icl"]
    if len(ic):
        picks.append(ic.loc[ic.mean_icl.idxmax()])
        if (ic.mean_icl < 0).any():
            picks.append(ic.loc[ic.mean_icl.idxmin()])
    seen, out = set(), []
    for r in picks:
        k = (int(r.layer), int(r["head"]))
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def _place_labels(ax, rows, p, lim):
    """Greedy label placement against every point of the panel, and the labels already placed."""
    fig = ax.figure
    fig.canvas.draw()
    pt = fig.dpi / 72
    pts = ax.transData.transform(np.c_[p.mean_natural.clip(-lim, lim), p.mean_icl.clip(-lim, lim)])
    weight = np.where(p.category == "none", 0.4, 1.0)
    box = ax.get_window_extent()
    taken = []
    for r in rows:
        x, y = float(np.clip(r.mean_natural, -lim, lim)), float(np.clip(r.mean_icl, -lim, lim))
        px, py = ax.transData.transform((x, y))
        text = f"L{int(r.layer)}H{int(r['head'])}"
        hw, hh = (1.75 * len(text) + 1.5) * pt, 4.2 * pt
        best, bc = None, np.inf
        dist = lambda q, b: np.hypot(np.maximum(np.maximum(b[0] - q[..., 0], q[..., 0] - b[2]), 0),
                                     np.maximum(np.maximum(b[1] - q[..., 1], q[..., 1] - b[3]), 0))
        col = pts[(p.category != "none").to_numpy()]
        for gap in (3, 4, 5.5, 8, 11, 15, 20):               # points between the marker centre and the text box
            for ang in np.arange(0, 360, 15):
                dx = (hw / pt + gap) * np.cos(np.radians(ang))
                dy = (hh / pt + gap) * np.sin(np.radians(ang))
                cx, cy = px + dx * pt, py + dy * pt
                b = (cx - hw, cy - hh, cx + hw, cy + hh)
                hit = (np.abs(pts[:, 0] - cx) < hw + 2 * pt) & (np.abs(pts[:, 1] - cy) < hh + 2 * pt)
                over = sum(b[0] < t[2] and t[0] < b[2] and b[1] < t[3] and t[1] < b[3] for t in taken)
                out = b[0] < box.x0 or b[2] > box.x1 or b[1] < box.y0 or b[3] > box.y1
                nearer = (dist(col, b) < dist(np.array([px, py]), b) - 0.5 * pt).sum()     # another head is closer
                cost = 3 * (weight * hit).sum() + 40 * over + 40 * out + 1.5 * nearer + 0.25 * gap
                if cost < bc:
                    best, bc, bb = (dx, dy), cost, b
        taken.append(bb)
        ax.annotate(text, (x, y), xytext=best, textcoords="offset points", fontsize=6, color="#222", zorder=6,
                    ha="center", va="center")
        # the labelled head is outlined in black and drawn on top; a leader line when the label is not right next to it
        sh = r.category == "shared"
        ax.scatter([x], [y], s=20 * (0.75 if sh else 1.0), marker="D" if sh else "o", facecolors=CAT_COLORS[r.category],
                   edgecolors="black", linewidths=0.8, zorder=5)
        ex = np.clip(px, bb[0] + pt, bb[2] - pt)
        ey = np.clip(py, bb[1] + 1.5 * pt, bb[3] - 1.5 * pt)
        if np.hypot(ex - px, ey - py) > 5 * pt:
            (lx, ly) = ax.transData.inverted().transform((ex, ey))
            ax.plot([lx, x], [ly, y], color="#222", lw=0.5, zorder=4.5, solid_capstyle="butt")


def draw_ni(ax, p, title, lim, ylim=None):
    """One panel of (a)."""
    band = dict(color="#f3f3f3", zorder=0, lw=0)
    ax.axvspan(-0.1, 0.1, **band)
    ax.axhspan(-0.1, 0.1, **band)
    ax.axhline(0, color="#555", lw=0.5, zorder=1)
    ax.axvline(0, color="#555", lw=0.5, zorder=1)
    ax.plot([-lim, lim], [-lim, lim], ls=(0, (3, 2)), color="#888", lw=0.6, zorder=1)
    none = p[p.category == "none"]
    ax.scatter(none.mean_natural.clip(-lim, lim), none.mean_icl.clip(-lim, lim), s=5, color=LIGHT,
               lw=0, zorder=2)
    for cat in ["natural", "icl", "shared"]:
        d = p[p.category == cat]
        if not len(d):
            continue
        x, y = d.mean_natural.to_numpy(), d.mean_icl.to_numpy()
        inside = (np.abs(x) <= lim) & (np.abs(y) <= lim)
        face, edge, lw = CAT_COLORS[cat], SHARED_EDGE if cat == "shared" else "white", 0.4
        sz = 20 * (0.75 if cat == "shared" else 1.0)
        ax.scatter(x[inside], y[inside], s=sz, marker="D" if cat == "shared" else "o", facecolors=face,
                   edgecolors=edge, linewidths=lw, zorder=3)
        for xx, yy in sorted(zip(x[~inside], y[~inside]), reverse=True):   # edge marker with its value
            cx, cy = np.clip(xx, -lim, lim), np.clip(yy, -lim, lim)
            mk = "v" if yy < -lim else "^" if yy > lim else ("<" if xx < -lim else ">")
            ax.scatter([cx], [cy], marker=mk, s=26, facecolors=face, edgecolors=edge,
                       linewidths=lw, zorder=4, clip_on=False)
            h = d[(d.mean_natural == xx) & (d.mean_icl == yy)].iloc[0]          # named, with both values
            ax.annotate(f"L{int(h.layer)}H{int(h['head'])}: Natural {xx:.1f}, copying {yy:.1f}".replace("-", "\u2212"), (cx, cy),
                        xytext=(6, 5), textcoords="offset points", fontsize=6, color="#222", va="center", zorder=6,
                        bbox=dict(fc="white", ec="none", pad=0.6))
    ts = 0.5 if lim <= 2 else 1.0
    ticks = np.arange(-math.floor(lim / ts) * ts, lim + ts / 2, ts)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(*(ylim or (-lim, lim)))
    ax.set_box_aspect((ylim[1] - ylim[0]) / (2 * lim) if ylim else 1.0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, pad=2)
    _place_labels(ax, story_heads(p[(p.mean_natural.abs() <= lim) & ~(p.mean_icl.abs() > lim)]), p, lim)


ZOOM = {"pythia-70m": 2.0}      # axis limit; heads beyond it are drawn at the edge with their values (L2H1)


def _tint(hex_color: str, a: float = 0.4) -> tuple:
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b)


N_HEADS = {"pythia-1.4b": 384, "olmo2-0425-1b": 256, "pythia-70m": 48, "olmo1b-0724": 256}


HATCH = "//////"


def draw_bars(ax, ww: pd.DataFrame, xlabel: bool = True) -> float:
    """Stacked bars, one per trained checkpoint: categories in the paper palette; within a category, heads that
    support repetition are solid and heads that suppress it are a light tint with stripes (colour-blind / print
    safe). Returns the tallest bar."""
    x = ww[ww.category != "none"].copy()
    steps = sorted(ww.step.unique())
    x["supports"] = [(_sign_of(r) < 0) for r in x.itertuples()]
    xs = np.arange(len(steps))
    bottom = np.zeros(len(steps))
    for cat in ["shared", "natural", "icl"]:
        for sup in (True, False):
            sel = (x.category == cat) & (x.supports == sup)
            v = np.array([(sel & (x.step == s)).sum() for s in steps])
            if not sup:        # suppressors: tint + stripes in the category colour (hatch colour = edgecolor)
                ax.bar(xs, v, bottom=bottom, color=_tint(CAT_COLORS[cat]), width=0.7, edgecolor=CAT_COLORS[cat],
                       hatch=HATCH, linewidth=0)
            else:
                ax.bar(xs, v, bottom=bottom, color=CAT_COLORS[cat], width=0.7, linewidth=0)
            # thin separator on top of each segment only: a full white outline hid one-head segments (~1.2 pt)
            for xi, vi, bi in zip(xs, v, bottom):
                if vi > 0:
                    ax.plot([xi - 0.35, xi + 0.35], [bi + vi, bi + vi], color="white", lw=0.35, zorder=3,
                            solid_capstyle="butt")
            if cat == "shared" and sup:
                ax.bar(xs, v, bottom=bottom, color="none", width=0.7, edgecolor=SHARED_EDGE, linewidth=0.4)
            bottom += v
    tested = ww.groupby("step").icl_tested.any()
    for i, b in enumerate(bottom):
        ax.text(i, b + 0.8, f"{int(b)}" + ("" if tested[steps[i]] else "\u2020"), ha="center", va="bottom", fontsize=6, color="#333")
    ax.set_xticks(xs, [step_label(s) for s in steps])
    if xlabel:
        ax.set_xlabel("Training step (not to scale)")
    ax.spines[["top", "right"]].set_visible(False)
    return float(bottom.max())


def _bars_legend():
    h = [Patch(facecolor=CAT_COLORS["shared"], edgecolor=SHARED_EDGE, linewidth=0.4, label=CAT_LABELS["shared"])]
    h += [Patch(color=CAT_COLORS[c], label=CAT_LABELS[c]) for c in ["natural", "icl"]]
    h += [Patch(facecolor="#777777", edgecolor="#777777", linewidth=0, label="Solid: supports repetition"),
          Patch(facecolor=_tint("#777777"), edgecolor="#777777", hatch=HATCH, linewidth=0,
                label="Striped: suppresses repetition")]
    return h


def one_model(w: pd.DataFrame, model: str, name: str):
    """Scatter of the final checkpoint and bars over training, for one model."""
    x = w[(w.model == model) & (w.step == FINAL[model])]
    fin = x[x.category != "none"]
    lim = ZOOM.get(model) or math.ceil(1.1 * max(fin.mean_natural.abs().max(), fin.mean_icl.abs().max()) / 0.5) * 0.5
    with plt.rc_context({**PRINT, "hatch.linewidth": 0.6}):
        fig = plt.figure(figsize=(6.3, 3.1))
        fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.2)     # before the labels are placed
        gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1], hspace=0.65, wspace=0.28)
        ax = fig.add_subplot(gs[:, 0])
        draw_ni(ax, x, f"(a) {NAMES[model]}, step {step_label(FINAL[model])} (final)\n"
                       f"Natural n={int(x.n_natural.max())}, copying n={int(x.n_icl.max())}", lim)
        ax.set_xlabel("ΔC, Natural\n← head supports | suppresses →")
        ax.set_ylabel("ΔC, copying    ← supports | suppresses →")
        b = fig.add_subplot(gs[0, 1])
        top = draw_bars(b, w[w.model == model])
        b.set_title(f"(b) {NAMES[model]} ({N_HEADS[model]} heads)", loc="left")
        b.set_ylabel("Heads with an effect")
        b.set_ylim(0, top * 1.18 + 1)
        sl, bl = _scatter_legend(), _bars_legend()
        fig.legend(handles=sl[:3] + bl[3:] + sl[3:], loc="lower center", ncol=3, frameon=False,
                   bbox_to_anchor=(0.5, -0.1), columnspacing=1.0, handletextpad=0.4)
        save(fig, name)
        plt.close(fig)


def two_models(w: pd.DataFrame, models, name: str):
    """Scatters side by side with the same limits, each above the bars of its model."""
    fins = [w[(w.model == m) & (w.step == FINAL[m])] for m in models]
    big = max(max(x[x.category != "none"].mean_natural.abs().max(), x[x.category != "none"].mean_icl.abs().max()) for x in fins)
    lim = math.ceil(1.1 * big / 0.5) * 0.5
    ys = pd.concat([x[x.category != "none"].mean_icl for x in fins])          # flat: y trimmed to the data, equal units
    ylim = (math.floor((ys.min() - 0.12) / 0.25) * 0.25, math.ceil((ys.max() + 0.2) / 0.25) * 0.25)
    with plt.rc_context({**PRINT, "hatch.linewidth": 0.6}):
        fig = plt.figure(figsize=(6.3, 3.75))
        fig.subplots_adjust(left=0.08, right=0.99, top=0.94, bottom=0.13)     # before the labels are placed
        gs = fig.add_gridspec(2, 2, height_ratios=[2.0, 1], hspace=0.46, wspace=0.12)
        top, bax = 0, []
        for i, (m, x) in enumerate(zip(models, fins)):
            ax = fig.add_subplot(gs[0, i])
            draw_ni(ax, x, f"{'(a) ' if i == 0 else ''}{NAMES[m]}, final (Natural n={int(x.n_natural.max())}, "
                           f"copying n={int(x.n_icl.max())})", lim, ylim=ylim)
            ax.set_xlabel("ΔC, Natural    ← head supports | suppresses →")
            if i == 0:
                ax.set_ylabel("ΔC, copying\n← supports | suppresses →")
            b = fig.add_subplot(gs[1, i], sharey=bax[0] if bax else None)
            top = max(top, draw_bars(b, w[w.model == m]))
            b.set_title(("(b) " if i == 0 else "") + f"{NAMES[m]} ({N_HEADS[m]} heads)")
            if i == 0:
                b.set_ylabel("Heads with an effect")
            bax.append(b)
        bax[0].set_ylim(0, top * 1.18 + 1)
        sl, bl = _scatter_legend(), _bars_legend()
        fig.legend(handles=sl[:3] + bl[3:] + sl[3:], loc="lower center", ncol=4, frameon=False,
                   bbox_to_anchor=(0.5, -0.065), columnspacing=1.0, handletextpad=0.4)
        save(fig, name)
        plt.close(fig)


def main():
    w = pd.read_parquet(TABLES / "head_effects.parquet")
    w = w[w["mode"] == "mean"]
    two_models(w, ("pythia-1.4b", "olmo2-0425-1b"), "main/fig2_heads")
    for m in ("olmo1b-0724", "pythia-70m"):
        one_model(w, m, f"appendix/heads_{m}")


if __name__ == "__main__":
    main()
