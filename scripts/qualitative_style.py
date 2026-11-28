"""Layout helpers for the representative-editing case panels."""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

SIZE = 768


REQUEST_WRAP = 95


FONTSIZE = 9


HEADER_FONTSIZE = 9


CASE_GAP = 0.04


HEADER_GAP = 0.02


BAR_TO_CAD_GAP = 0.04


CAD_WSPACE = 0.01


BAR_HEIGHT_SCALE = 0.9


SCORE_FONTSIZE = 7.5


SCORE_INSET = (0.96, 0.04)


def apply_paper_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": FONTSIZE,
            "axes.titlesize": FONTSIZE,
            "axes.labelsize": FONTSIZE,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig, dest: Path) -> list[Path]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in ("pdf", "png"):
        path = dest.with_suffix(f".{ext}")
        fig.savefig(path, dpi=300, bbox_inches=None, facecolor="white")
        written.append(path)
    return written


def load_rgb(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    img = ImageOps.contain(img, (SIZE, SIZE), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (SIZE, SIZE), (255, 255, 255))
    x = (SIZE - img.width) // 2
    y = (SIZE - img.height) // 2
    canvas.paste(img, (x, y))
    return np.asarray(canvas)


def show_missing_x(ax) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_box_aspect(1)
    ax.set_facecolor("#FAFAFA")
    kw = dict(color="#C4C4C4", lw=2.6, solid_capstyle="round", clip_on=False)
    ax.plot([0.22, 0.78], [0.22, 0.78], **kw)
    ax.plot([0.78, 0.22], [0.22, 0.78], **kw)


def show_cell(ax, path: Path | None, *, score: str | None = None) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#D4D4D4")
        sp.set_linewidth(0.6)
    if path is None or not Path(path).is_file():
        show_missing_x(ax)
    else:
        ax.imshow(load_rgb(path), aspect="equal")
        ax.set_box_aspect(1)
    if score is not None:
        ax.text(
            SCORE_INSET[0],
            SCORE_INSET[1],
            score,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=SCORE_FONTSIZE,
            color="#222222",
            bbox={
                "boxstyle": "square,pad=0.12",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.82,
            },
            clip_on=False,
        )


def draw_request_bar(ax, letter: str, case_id: str, request: str) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#EDEDED")
    for sp in ax.spines.values():
        sp.set_color("#D8D8D8")
        sp.set_linewidth(0.5)
    prefix = f"({letter})  {case_id}   "
    wrapped = textwrap.fill(prefix + request, width=REQUEST_WRAP)
    ax.text(
        0.008,
        0.5,
        wrapped,
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=FONTSIZE,
        color="#2A2A2A",
        linespacing=1.28,
        clip_on=False,
    )


def format_diff_f1(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.3f}"


def _bar_height_in(line_count: int) -> float:
    line_h = (FONTSIZE / 72.0) * 1.42
    return max(0.32, line_count * line_h + 0.08) * BAR_HEIGHT_SCALE
