"""Paths, names, step labels, colours and text style shared by the paper figures."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLES = Path(os.environ.get("REPETITION_TABLES", ROOT / "data" / "tables"))     # read
FIGURES = Path(os.environ.get("REPETITION_FIGURES", ROOT / "figures"))           # written

NAMES = {"pythia-70m": "Pythia-70M", "pythia-410m": "Pythia-410M", "pythia-1.4b": "Pythia-1.4B",
         "olmo1b-0724": "OLMo-1B-0724", "olmo2-0425-1b": "OLMo-2-1B", "olmo3-7b": "Olmo-3-7B"}
FINAL = {"pythia-1.4b": 143000, "pythia-70m": 143000, "olmo1b-0724": 1454000, "olmo2-0425-1b": 1907359}
COPY = "Copying"                       # display name of the condition called "icl" in the code and the tables
NAT, ICL, BOTH = "#e74c3c", "#3498db", "#9b59b6"

PRINT = {"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "pdf.fonttype": 42, "font.size": 7,
         "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
         "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5}


def step_label(s) -> str:
    """0, 512, 1K, 143K, 1.45M, 1.91M."""
    s = int(s)
    if s >= 10 ** 6:
        return f"{s / 1e6:.2f}M"
    return f"{s // 1000}K" if s >= 1000 and s % 1000 == 0 else str(s)


def save(fig, name: str):
    """figures/{name}.pdf, without a creation date, so that the same data give the same file."""
    out = FIGURES / f"{name}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white", metadata=dict(CreationDate=None, Creator=None, Producer=None))
    print(f"wrote {out}")
