"""Scatter and confidence intervals for the task-difficulty figure."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy import stats

from paper_style import CONDITION_COLORS as _PAPER_COLORS
from paper_style import CONDITION_ORDER, DIFFICULTY_ORDER, apply_paper_style

STATS_OUT = Path("artifacts/r1")

CONDITION_COLORS = dict(_PAPER_COLORS)


CONDITION_LABELS = {
    "Benchmark Baseline": "NeuralCAD-Edit",
    "Visual Target Only": "Visual Hypotheses",
    "Harness Only": "Intent-Aware Editing",
    "DIA-CAD": "DIA-CAD",
}


PANELS = [
    ("chamfer", "Chamfer Similarity", "(a)"),
    ("volume_f1", "Volume F1", "(b)"),
    ("diff_f1", "Diff F1", "(c)"),
]


DODGE = {
    "Benchmark Baseline": -0.27,
    "Visual Target Only": -0.09,
    "Harness Only": 0.09,
    "DIA-CAD": 0.27,
}


RNG = np.random.default_rng(4)


TCRIT_15 = float(stats.t.ppf(0.975, 15))


BW = 0.16


FIG_A_W_CM = 15.0


FIG_A_H_CM = 8.0


FIG_A_DPI = 300


def save_figure_final_size(fig: plt.Figure, dest_stem: Path, width_cm: float, height_cm: float) -> list[Path]:
    """Save at the intended print size so 9–10 pt type is not later downscaled."""
    dest_stem = Path(dest_stem)
    dest_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.set_size_inches(width_cm / 2.54, height_cm / 2.54)
    written: list[Path] = []
    for ext in ("svg", "pdf", "png"):
        out = dest_stem.with_suffix(f".{ext}")
        fig.savefig(
            out,
            dpi=FIG_A_DPI,
            bbox_inches=None,
            pad_inches=0,
            facecolor="white",
            edgecolor="none",
        )
        written.append(out)
    return written


def group_vals(rows, cond, difficulty, metric):
    recs = [
        r
        for r in rows
        if r["condition"] == cond and r["difficulty"] == difficulty
    ]
    vals = np.array([r[metric] for r in recs], dtype=float)
    invalid = np.array([r["invalid"] for r in recs], dtype=bool)
    return vals, invalid


def mean_ci95(vals):
    n = len(vals)
    m = float(np.mean(vals))
    if n < 2:
        return m, m, m
    sem = float(np.std(vals, ddof=1) / math.sqrt(n))
    h = TCRIT_15 * sem
    return m, m - h, m + h


def jitter(n):
    return RNG.uniform(-0.028, 0.028, size=n)


def condition_legend_handles(marker="o", msize=1.0):
    handles = []
    for cond in CONDITION_ORDER:
        handles.append(
            Line2D(
                [0],
                [0],
                color=CONDITION_COLORS[cond],
                marker=marker,
                linestyle="none",
                markersize=msize,
                markerfacecolor=CONDITION_COLORS[cond],
                markeredgecolor="white",
                markeredgewidth=0.4,
                label=CONDITION_LABELS[cond],
            )
        )
    return handles


def status_legend_handles():
    return [
        Line2D(
            [0],
            [0],
            color="#444444",
            marker="o",
            linestyle="none",
            markersize=5.0,
            markerfacecolor="#444444",
            markeredgewidth=0,
            alpha=0.85,
            label="valid output",
        ),
        Line2D(
            [0],
            [0],
            color="#444444",
            marker="x",
            linestyle="none",
            markersize=6.0,
            markeredgewidth=0.95,
            alpha=0.62,
            label="invalid output",
        ),
    ]


def style_axes_a(ax, ylabel, label):
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(DIFFICULTY_ORDER, fontsize=9)
    ax.set_xlim(-0.52, 2.52)
    ax.set_ylim(-0.05, 1.02)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="x", labelsize=9, pad=1.2)
    ax.tick_params(axis="y", labelsize=9, labelleft=True, pad=1.2)
    ax.set_ylabel(ylabel, fontsize=9.5, labelpad=2.5)
    ax.axhline(0.0, color="#C8C8C8", linewidth=0.45, zorder=1)
    ax.text(
        -0.08,
        1.05,
        label,
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=10,
        va="bottom",
        ha="left",
    )
    ax.yaxis.grid(True, color="#EEEEEE", linewidth=0.45)
    ax.set_axisbelow(True)


def plot_version_a(rows):
    apply_paper_style()
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
        }
    )
    fig = plt.figure(figsize=(FIG_A_W_CM / 2.54, FIG_A_H_CM / 2.54))
    outer = fig.add_gridspec(
        nrows=2,
        ncols=1,
        height_ratios=[0.31, 1.00],
        hspace=0.13,
        left=0.085,
        right=0.995,
        top=0.99,
        bottom=0.12,
    )
    leg_host = fig.add_subplot(outer[0])
    leg_host.set_axis_off()
    inner = outer[1].subgridspec(1, 3, wspace=0.25)
    axes = [fig.add_subplot(inner[0, i]) for i in range(3)]
    for ax, (metric, ylabel, label) in zip(axes, PANELS):
        for cond in CONDITION_ORDER:
            color = CONDITION_COLORS[cond]
            xs_mean, ys_mean, ylo, yhi = [], [], [], []
            for i, dlab in enumerate(DIFFICULTY_ORDER):
                vals, invalid = group_vals(rows, cond, dlab, metric)
                x0 = i + DODGE[cond]
                j = jitter(len(vals))
                ax.scatter(
                    x0 + j[~invalid],
                    vals[~invalid],
                    s=12,
                    c=color,
                    marker="o",
                    alpha=0.26,
                    linewidths=0,
                    zorder=2,
                    clip_on=True,
                )
                n_inv = int(invalid.sum())
                if n_inv:
                    inv_off = (
                        np.linspace(-0.034, 0.034, n_inv) if n_inv > 1 else np.array([0.0])
                    )
                    ax.scatter(
                        x0 + inv_off,
                        np.zeros(n_inv),
                        s=22,
                        c=color,
                        marker="x",
                        linewidths=0.85,
                        alpha=0.62,
                        zorder=4,
                        clip_on=False,
                    )
                m, lo, hi = mean_ci95(vals)
                lo_c = min(max(lo, 0.0), m)
                hi_c = max(min(hi, 1.0), m)
                xs_mean.append(x0)
                ys_mean.append(m)
                ylo.append(m - lo_c)
                yhi.append(hi_c - m)
            ax.errorbar(
                xs_mean,
                ys_mean,
                yerr=np.vstack([ylo, yhi]),
                color=color,
                marker="o",
                linestyle="none",
                capsize=1.6,
                capthick=0.7,
                elinewidth=0.70,
                markersize=6.0,
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.45,
                alpha=1.0,
                zorder=5,
                clip_on=True,
            )
        style_axes_a(ax, ylabel, label)

    finish_figure_a(fig, axes, leg_host)
    return save_figure_final_size(
        fig, OUT / "figure_a_version_a_scatter_ci95", FIG_A_W_CM, FIG_A_H_CM
    )


def write_stats(rows):
    path = STATS_OUT / "figure_a_group_stats.csv"
    STATS_OUT.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "condition",
                "difficulty",
                "metric",
                "n",
                "n_invalid",
                "mean",
                "ci95_lo",
                "ci95_hi",
                "median",
            ]
        )
        for cond in CONDITION_ORDER:
            for dlab in DIFFICULTY_ORDER:
                for metric, _, _ in PANELS:
                    vals, invalid = group_vals(rows, cond, dlab, metric)
                    m, lo, hi = mean_ci95(vals)
                    w.writerow(
                        [
                            cond,
                            dlab,
                            metric,
                            len(vals),
                            int(invalid.sum()),
                            f"{m:.6f}",
                            f"{lo:.6f}",
                            f"{hi:.6f}",
                            f"{float(np.median(vals)):.6f}",
                        ]
                    )
    return path
