from __future__ import annotations

import argparse
import csv
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import qualitative_style as style

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/r1"
SCORES = ROOT / "data/quality_per_case"
TILES = ROOT / "images/r1/fig6_tiles"
NEW = "Intent-Free Enhanced Editing"
LABELS = [
    ("input", "Input", None, None),
    ("gt", "Ground\nTruth", None, None),
    ("neuralcad", "NeuralCAD-\nEdit", "NeuralCAD-Edit", "1_neuralCAD-Edit_baseline_per_case.csv"),
    ("visual", "Visual\nHypotheses", "Visual Hypotheses", "2_visual_target_only_per_case.csv"),
    ("intent_free", "Intent-Free\nEnhanced\nEditing", NEW, "5_intent_free_enhanced_editing_per_case.csv"),
    ("harness", "Intent-Aware\nEditing", "Intent-Aware Editing", "3_harness_only_per_case.csv"),
    ("dia", "DIA-CAD\n(Ours)", "DIA-CAD", "4_DIA-CAD_ours_per_case.csv"),
]
EXPECTED = [
    ("easy_001", "z_corner"), ("medium_005", "x_corner"), ("hard_010", "back"),
    ("hard_005", "z_corner"), ("hard_001", "z_corner"),
]

def indexed(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    index = {r["case_id"]: r for r in rows}
    assert len(index) == len(rows), path
    return index

def load_cases():
    archive = json.loads((DATA / "fig6-cases.json").read_text(encoding="utf-8"))
    assert [(row["case_id"], row["view"]) for row in archive] == EXPECTED
    verified = indexed(DATA / "fig6-diff-f1.csv")
    group_scores = {key: indexed(SCORES / filename) for key, _, _, filename in LABELS if filename}
    assert set(verified) == {case for case, _ in EXPECTED}
    cases = []
    for original in archive:
        cid = original["case_id"]
        cells = {}
        for key, _, column, _ in LABELS:
            tile = original["tiles"][key]
            path = TILES / cid / tile if tile else None
            score = None
            if column:
                row = group_scores[key][cid]
                assert row["request_id"] == original["request_id"]
                assert row["error"] in ("", "missing_pred_stl")
                invalid = row["error"] == "missing_pred_stl"
                score = float(row["diff_f1"])
                assert invalid == (path is None), (cid, key)
                assert not invalid or score == 0
                assert f"{score:.3f}" == verified[cid][column], (cid, key)
                if key != "intent_free":
                    assert score == original["scores"][key], (cid, key)
            if path is not None:
                with Image.open(path) as tile:
                    assert tile.width == tile.height and tile.width >= 512
            cells[key] = (path, score)
        cases.append((cid, original["edit_request"], cells))
    return cases

def compose(cases, output):
    style.apply_paper_style()
    width = 18.0 / 2.54
    left = right = 0.10
    top = bottom = 0.06
    header = 0.36 + style.HEADER_FONTSIZE / 72 * 2.2
    avail = width - left - right
    square = avail / (len(LABELS) + (len(LABELS) - 1) * style.CAD_WSPACE)
    gap = square * style.CAD_WSPACE
    bars = []
    for index, (cid, request, _) in enumerate(cases):
        lines = textwrap.wrap(f"({chr(97+index)})  {cid}   {request}", width=style.REQUEST_WRAP)
        bars.append(style._bar_height_in(len(lines)))
    height = (top + header + style.HEADER_GAP + sum(bars) + len(cases) * (style.BAR_TO_CAD_GAP + square)
              + (len(cases)-1) * style.CASE_GAP + bottom)
    fig = plt.figure(figsize=(width, height), facecolor="white")

    def box(x, y, w, h):
        return fig.add_axes([x/width, y/height, w/width, h/height])

    y = height - top - header
    for col, (_, title, _, _) in enumerate(LABELS):
        ax = box(left + col * (square + gap), y, square, header)
        ax.axis("off")
        ax.text(0.5, 0.42, title, ha="center", va="center", fontsize=style.HEADER_FONTSIZE,
                color="#222222", linespacing=1.15)
    y -= style.HEADER_GAP
    for index, (cid, request, cells) in enumerate(cases):
        y -= bars[index]
        style.draw_request_bar(box(left, y, avail, bars[index]), chr(97 + index), cid, request)
        y -= style.BAR_TO_CAD_GAP + square
        for col, (key, _, _, _) in enumerate(LABELS):
            path, score = cells[key]
            label = style.format_diff_f1(score) if score is not None else None
            style.show_cell(box(left + col * (square + gap), y, square, square), path, score=label)
        if index < len(cases) - 1:
            y -= style.CASE_GAP

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        for label in ax.texts:
            assert fig.bbox.contains(*label.get_window_extent(renderer).p0)
            assert fig.bbox.contains(*label.get_window_extent(renderer).p1)
    assert len(fig.axes) == 47
    assert len(fig.axes[-1].images) == 1
    for path in style.save_figure(fig, output / "Fig6-five-configurations"):
        print(path)
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild Figure 6 from archived scores and render tiles.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/r1")
    args = parser.parse_args()
    compose(load_cases(), args.output_dir)
