"""Shared publication style for DIA-CAD result figures (Fig. 4–5, Table 1)."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# Okabe–Ito, restrained academic palette. Same method colors everywhere.
CONDITION_COLORS = {
    "Benchmark Baseline": "#4D4D4D",
    "Visual Target Only": "#56B4E9",
    "Harness Only": "#0072B2",
    "DIA-CAD": "#D55E00",
    "gpt-5.2": "#999999",
    "Human baseline": "#009E73",
    "gemini-3-pro": "#CC79A7",
    "claude-sonnet-4.5": "#E69F00",
}

CONDITION_MARKERS = {
    "Benchmark Baseline": "s",
    "Visual Target Only": "D",
    "Harness Only": "v",
    "DIA-CAD": "o",
    "gpt-5.2": "s",
    "Human baseline": "^",
}

CONDITION_LINESTYLES = {
    "Benchmark Baseline": "--",
    "Visual Target Only": ":",
    "Harness Only": "-.",
    "DIA-CAD": "-",
    "gpt-5.2": "--",
    "Human baseline": ":",
}

DIFFICULTY_ORDER = ["Easy", "Medium", "Hard"]
CONDITION_ORDER = [
    "Benchmark Baseline",
    "Visual Target Only",
    "Harness Only",
    "DIA-CAD",
]


def apply_paper_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "none",
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.4,
            "lines.markersize": 6.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        }
    )


def save_figure(fig: plt.Figure, dest_stem: Path, dpi: int = 300) -> list[Path]:
    dest_stem = Path(dest_stem)
    dest_stem.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for ext in ("svg", "pdf", "png"):
        out = dest_stem.with_suffix(f".{ext}")
        fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.04)
        written.append(out)
    return written
