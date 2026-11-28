"""Relative performance versus additional inference cost for Figure 5."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from paper_style import apply_paper_style

ABS_CSV = Path("artifacts/r1/five-group-by-difficulty.csv")

FIG_DPI = 300


FIG_2X2_W_CM = 14.0


FIG_2X2_H_CM = 14.0


X_MIN = -0.045


X_MAX = 1.08


DIFFS = ("Easy", "Medium", "Hard")


METHODS = ("Visual Hypotheses", "Intent-Aware Editing", "DIA-CAD")


REF_LABEL = "NeuralCAD-Edit"


COLORS = {
    REF_LABEL: "#4D4D4D",
    "Visual Hypotheses": "#56B4E9",
    "Intent-Aware Editing": "#009E73",
    "DIA-CAD": "#D55E00",
}


MARKERS = {"Easy": "o", "Medium": "s", "Hard": "^"}


MARKER_SIZE = {"Easy": 46, "Medium": 40, "Hard": 54}


LINE_WIDTH = 0.95


PANELS = [
    ("rel_valid_pct", "(a) Valid Output Rate", "Validity gain (%)"),
    ("rel_chamfer_pct", "(b) Chamfer Similarity", "Chamfer gain (%)"),
    ("rel_volume_f1_pct", "(c) Volume F1", "Volume F1 gain (%)"),
    ("rel_diff_f1_pct", "(d) Diff F1", "Diff F1 gain (%)"),
]


def _f(x) -> float:
    return float(x)


def rel_gain(value: float, baseline: float) -> float:
    if baseline == 0.0:
        raise ZeroDivisionError("NeuralCAD-Edit baseline is 0; relative gain is undefined")
    return (value - baseline) / baseline * 100.0


def load_plot_rows() -> list[dict]:
    abs_rows = []
    with ABS_CSV.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            abs_rows.append(
                {
                    "difficulty": row["Difficulty"],
                    "configuration": row["Configuration"],
                    "valid_rate": _f(row["Valid Rate"]),
                    "chamfer": _f(row["Chamfer"]),
                    "volume_f1": _f(row["Volume F1"]),
                    "diff_f1": _f(row["Diff F1"]),
                    "mean_cost": _f(row["Mean Cost/Task"]),
                }
            )
    ref = {r["difficulty"]: r for r in abs_rows if r["configuration"] == REF_LABEL}
    if set(ref) != set(DIFFS):
        raise RuntimeError(f"NeuralCAD-Edit difficulties {sorted(ref)} != {list(DIFFS)}")
    rows = []
    for r in abs_rows:
        if r["configuration"] == REF_LABEL:
            continue
        b = ref[r["difficulty"]]
        rows.append(
            {
                "difficulty": r["difficulty"],
                "configuration": r["configuration"],
                "delta_cost": r["mean_cost"] - b["mean_cost"],
                "rel_valid_pct": rel_gain(r["valid_rate"], b["valid_rate"]),
                "rel_chamfer_pct": rel_gain(r["chamfer"], b["chamfer"]),
                "rel_volume_f1_pct": rel_gain(r["volume_f1"], b["volume_f1"]),
                "rel_diff_f1_pct": rel_gain(r["diff_f1"], b["diff_f1"]),
                "baseline_valid_rate": b["valid_rate"],
                "baseline_chamfer": b["chamfer"],
                "baseline_volume_f1": b["volume_f1"],
                "baseline_diff_f1": b["diff_f1"],
            }
        )
    return rows


def write_plotdata(rows: list[dict], path: Path) -> None:
    fields = [
        "difficulty",
        "configuration",
        "delta_cost",
        "rel_valid_pct",
        "rel_chamfer_pct",
        "rel_volume_f1_pct",
        "rel_diff_f1_pct",
        "baseline_valid_rate",
        "baseline_chamfer",
        "baseline_volume_f1",
        "baseline_diff_f1",
        "is_reference",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerow(
            {
                "difficulty": "all",
                "configuration": REF_LABEL,
                "delta_cost": "0.00000000",
                "rel_valid_pct": "0.00000000",
                "rel_chamfer_pct": "0.00000000",
                "rel_volume_f1_pct": "0.00000000",
                "rel_diff_f1_pct": "0.00000000",
                "baseline_valid_rate": "",
                "baseline_chamfer": "",
                "baseline_volume_f1": "",
                "baseline_diff_f1": "",
                "is_reference": "1",
            }
        )
        for row in rows:
            out = {k: (f"{row[k]:.8f}" if isinstance(row[k], float) else row[k]) for k in fields if k != "is_reference"}
            out["is_reference"] = "0"
            w.writerow(out)


def save_final(fig: plt.Figure, dest_stem: Path, width_cm: float, height_cm: float) -> list[Path]:
    dest_stem = Path(dest_stem)
    dest_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.set_size_inches(width_cm / 2.54, height_cm / 2.54)
    written: list[Path] = []
    for ext in ("png", "pdf", "svg"):
        out = dest_stem.with_suffix(f".{ext}")
        fig.savefig(
            out,
            dpi=FIG_DPI,
            bbox_inches=None,
            pad_inches=0,
            facecolor="white",
            edgecolor="none",
        )
        written.append(out)
    return written


def y_limits(vals: np.ndarray) -> tuple[float, float]:
    y_lo = min(0.0, float(np.min(vals)))
    y_hi = max(0.0, float(np.max(vals)))
    span = max(y_hi - y_lo, 1e-6)
    return y_lo - 0.18 * span, y_hi + 0.26 * span


def _marker_handle(color: str, marker: str, label: str, msize: float) -> Line2D:
    return Line2D(
        [0],
        [0],
        color="none",
        marker=marker,
        markersize=msize,
        markerfacecolor=color,
        markeredgecolor="white",
        markeredgewidth=0.45,
        linestyle="none",
        label=label,
    )


def difficulty_handles() -> list[Line2D]:
    sizes = {"Easy": 7.0, "Medium": 6.6, "Hard": 7.6}
    return [_marker_handle("#333333", MARKERS[d], d, sizes[d]) for d in DIFFS]


def draw_panel(ax, rows: list[dict], metric: str, title: str, ylabel: str) -> None:
    ys = np.array([r[metric] for r in rows], dtype=float)
    y_lo, y_hi = y_limits(ys)
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(y_lo, y_hi)
    ax.axhline(0.0, color="#888888", linewidth=0.75, zorder=2)
    ax.axvline(0.0, color="#E0E0E0", linewidth=0.5, zorder=1)
    ax.yaxis.grid(True, color="#EEEEEE", linewidth=0.45)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=9, pad=3.0)
    ax.set_ylabel(ylabel, fontsize=8.5, labelpad=2.0)
    ax.tick_params(axis="x", labelsize=8.5, pad=1.2)
    ax.tick_params(axis="y", labelsize=8.5, pad=1.0)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    # ax.scatter(
    #     [0.0],
    #     [0.0],
    #     s=28,
    #     c=COLORS[REF_LABEL],
    #     marker="o",
    #     linewidths=0.35,
    #     edgecolors="white",
    #     zorder=5,
    # )

    by_method: dict[str, list[dict]] = {m: [] for m in METHODS}
    for row in rows:
        by_method[row["configuration"]].append(row)
    for method in METHODS:
        pts = sorted(by_method[method], key=lambda r: DIFFS.index(r["difficulty"]))
        xs = [p["delta_cost"] for p in pts]
        ys_m = [p[metric] for p in pts]
        # ax.plot(
        #     xs,
        #     ys_m,
        #     color=COLORS[method],
        #     linewidth=LINE_WIDTH,
        #     alpha=0.55,
        #     solid_capstyle="round",
        #     solid_joinstyle="round",
        #     zorder=3,
        # )
        for p in pts:
            ax.scatter(
                [p["delta_cost"]],
                [p[metric]],
                s=MARKER_SIZE[p["difficulty"]],
                c=COLORS[method],
                marker=MARKERS[p["difficulty"]],
                linewidths=0.45,
                edgecolors="white",
                zorder=6,
            )


def plot_2x2(rows: list[dict], dest: Path) -> list[Path]:
    apply_paper_style()
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9})
    fig = plt.figure(figsize=(FIG_2X2_W_CM / 2.54, FIG_2X2_H_CM / 2.54))
    axes = fig.subplots(2, 2).ravel()
    fig.subplots_adjust(left=0.12, right=0.985, top=0.86, bottom=0.08, wspace=0.34, hspace=0.34)
    add_shared_legend(fig, y_cfg=0.975, y_diff=0.935, fontsize=8.0)
    for ax, (metric, title, ylabel) in zip(axes, PANELS):
        draw_panel(ax, rows, metric, title, ylabel)
    fig.text(
        0.55,
        0.016,
        "Additional inference cost per task (USD)",
        ha="center",
        va="bottom",
        fontsize=9.5,
    )
    return save_final(fig, dest, FIG_2X2_W_CM, FIG_2X2_H_CM)
