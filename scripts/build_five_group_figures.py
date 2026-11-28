from __future__ import annotations

import csv
import argparse
import math
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import plot_figure_a as f4
import plot_figure_5 as f5

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SCORE_DIR = DATA / "quality_per_case"
PUBLISHED = DATA / "r1"
COST = PUBLISHED / "cost/cost-summary.csv"
NEW = "Intent-Free Enhanced Editing"
NEW_COLOR = "#CC79A7"
METRICS = ("chamfer", "volume_f1", "diff_f1")
RAW_METRICS = ("chamfer_similarity_norm", "volume_f1", "diff_f1")
ORDER = ("Benchmark Baseline", "Visual Target Only", NEW, "Harness Only", "DIA-CAD")
DISPLAY = dict(zip(ORDER, ("NeuralCAD-Edit", "Visual Hypotheses", NEW, "Intent-Aware Editing", "DIA-CAD"), strict=True))
SCORES = (
    "1_neuralCAD-Edit_baseline_per_case.csv",
    "2_visual_target_only_per_case.csv",
    "5_intent_free_enhanced_editing_per_case.csv",
    "3_harness_only_per_case.csv",
    "4_DIA-CAD_ours_per_case.csv",
)
COST_NAMES = {DISPLAY[k]: DISPLAY[k] for k in ORDER}
COST_NAMES["NeuralCAD-Edit"] = "NeuralCAD-Edit Baseline"
DIFFICULTIES = ("Easy", "Medium", "Hard")

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    assert len(read(path)) == len(rows)

def score_data():
    data = []
    request_ids = None
    for key, filename in zip(ORDER, SCORES, strict=True):
        path = SCORE_DIR / filename
        rows = read(path)
        assert len(rows) == len({r["case_id"] for r in rows}) == 48
        assert Counter(r["difficulty"] for r in rows) == {"easy":16, "medium":16, "hard":16}
        ids = {(r["case_id"], r["request_id"], r["difficulty"]) for r in rows}
        if request_ids is None:
            request_ids = ids
        assert ids == request_ids
        for r in rows:
            invalid = r["error"] == "missing_pred_stl"
            assert not r["error"] or invalid, r
            values = {out: float(r[inp]) for out, inp in zip(METRICS, RAW_METRICS, strict=True)}
            if invalid:
                assert all(value == 0 for value in values.values())
            data.append(dict(case_id=r["case_id"], difficulty=r["difficulty"].capitalize(),
                             condition=key, invalid=invalid, **values))
    return data

def cost_data():
    archive = {(r["configuration"], r["difficulty"]): r for r in read(COST)
               if r["cost_scope"] == "end_to_end_provisional"}
    assert len(archive) == 16
    per_case = read(DATA / "usage/5_intent_free_enhanced_editing_usage.csv")
    assert len(per_case) == len({r["case_id"] for r in per_case}) == 48
    results = {}
    for group in DISPLAY.values():
        for difficulty in ("All", *DIFFICULTIES):
            if group == NEW:
                rs = [r for r in per_case if difficulty == "All" or r["difficulty"] == difficulty.lower()]
                total = Decimal(0)
                n_obs = 0
                for r in rs:
                    i, o, t = (int(r[k]) for k in ("input_tokens", "output_tokens", "total_tokens"))
                    assert i+o == t
                    microdollars = Decimal(5*i+30*o)/1_000_000
                    assert microdollars == Decimal(r["cost_usd"])
                    if r["note"] == "missing_usage_died_at_ingest":
                        assert t == 0 and r["status"] == "running"
                    else:
                        assert t > 0
                        n_obs += 1
                    total += microdollars
                results[(group, difficulty)] = (total, len(rs), n_obs, 0, "data/usage/5_intent_free_enhanced_editing_usage.csv")
            else:
                r = archive[(COST_NAMES[group], difficulty.lower())]
                results[(group, difficulty)] = (
                    Decimal(r["observed_cost_usd"]), int(r["n_tasks"]),
                    int(r["n_reported_components_present"]), int(r["n_rerun_substitutes"]),
                    "data/r1/cost/cost-summary.csv",
                )
    assert results[(NEW,"All")][:4] == (Decimal("31.525965"), 48, 41, 0)
    return results

def table_and_difficulty(rows, costs, output):
    per_diff = []
    overall = []
    for d in ("All", *DIFFICULTIES):
        for key in ORDER:
            selected = [r for r in rows if r["condition"] == key and (d == "All" or r["difficulty"] == d)]
            n = len(selected)
            valid = sum(not r["invalid"] for r in selected)
            means = {m: math.fsum(r[m] for r in selected)/n for m in METRICS}
            label = DISPLAY[key]
            amount, n_cost, n_obs, n_rerun, source = costs[(label, d)]
            assert n_cost == n == (48 if d == "All" else 16)
            if d == "All":
                display_valid = (Decimal(valid)*100/n).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
                overall.append({
                    "Configuration": label if key != "DIA-CAD" else "DIA-CAD (ours)",
                    "Valid Output Rate": f"{display_valid}%",
                    "Chamfer Sim.": f'{means["chamfer"]:.3f}',
                    "Volume F1": f'{means["volume_f1"]:.3f}',
                    "Diff F1": f'{means["diff_f1"]:.3f}',
                })
            else:
                per_diff.append({
                    "Difficulty": d, "Configuration": label, "Tasks": n, "Valid n": valid,
                    "Valid Rate": f"{valid/n:.12f}", "Chamfer": f'{means["chamfer"]:.12f}',
                    "Volume F1": f'{means["volume_f1"]:.12f}', "Diff F1": f'{means["diff_f1"]:.12f}',
                    "Mean Cost/Task": f"{amount/n:.12f}", "Visible Total Cost USD": f"{amount:.6f}",
                    "Cost Components Covered": n_obs, "CAD-loop Rerun Substitutes": n_rerun,
                    "Cost Incomplete Cases": n-n_obs, "Cost Source": source,
                })
    assert overall == read(PUBLISHED / "Table3-five-configurations.csv")
    write(output / "Table3-five-configurations.csv", overall)
    write(output / "five-group-by-difficulty.csv", per_diff)
    return per_diff

def build_fig4(rows, output):
    f4.CONDITION_ORDER = ORDER
    f4.CONDITION_COLORS[NEW] = NEW_COLOR
    f4.CONDITION_LABELS[NEW] = NEW
    f4.DODGE = dict(zip(ORDER, (-0.30, -0.15, 0.0, 0.15, 0.30), strict=True))
    f4.OUT = f4.STATS_OUT = output
    f4.FIG_A_H_CM = 8.5
    original_save = f4.save_figure_final_size

    def finish(fig, axes, host):
        axes[1].set_xlabel("Task difficulty", fontsize=9.5, labelpad=3.62)
        methods = f4.condition_legend_handles(msize=5.8)
        for handles, y in ((methods[:3], .86), (methods[3:], .57), (f4.status_legend_handles(), .25)):
            legend = host.legend(handles=handles, ncol=len(handles), loc="center", bbox_to_anchor=(.5,y),
                                 frameon=False, fontsize=8.5, handletextpad=.42, columnspacing=1.15,
                                 borderaxespad=0, borderpad=0)
            if y > .25:
                host.add_artist(legend)

    def save(fig, _, width, height):
        return original_save(fig, output / "Fig4-five-configurations", width, height)

    f4.finish_figure_a = finish
    f4.save_figure_final_size = save
    f4.plot_version_a(rows)
    plt.close("all")
    csv_path = f4.write_stats(rows)
    target = output / "Fig4-group-stats.csv"
    csv_path.replace(target)
    stats = read(target)
    assert len(stats) == 45 and all(int(r["n"]) == 16 for r in stats)
    old = {(r["condition"],r["difficulty"],r["metric"]):r
           for r in read(DATA / "derived/figure_a_group_stats.csv")}
    for r in stats:
        if r["condition"] != NEW:
            origin = old[(r["condition"],r["difficulty"],r["metric"])]
            assert all(abs(float(r[k])-float(origin[k])) <= 0.0000010001
                       for k in ("n","n_invalid","mean","ci95_lo","ci95_hi","median"))
    write(target,[{**r,"condition":DISPLAY[r["condition"]]} for r in stats])

def build_fig5(per_diff, output):
    f5.ABS_CSV = output / "five-group-by-difficulty.csv"
    f5.METHODS = tuple(DISPLAY[k] for k in ORDER[1:])
    f5.COLORS[NEW] = NEW_COLOR

    def shared_legend(fig, y_cfg, y_diff, fontsize=8):
        styles = [([f5._marker_handle(f5.COLORS[name], "o", name, 7.2) for name in f5.METHODS], y_cfg, 1.05),
                  (f5.difficulty_handles(), y_diff, 1.60)]
        for handles, y, space in styles:
            fig.legend(handles=handles, loc="upper center", ncol=len(handles),
                       bbox_to_anchor=(.50, y), frameon=False, fontsize=fontsize,
                       handletextpad=.35, columnspacing=space, borderaxespad=0)

    f5.add_shared_legend = shared_legend
    plot = f5.load_plot_rows()
    assert len(plot) == 12
    assert {(p["configuration"],p["difficulty"]) for p in plot} == {(m,d) for m in f5.METHODS for d in DIFFICULTIES}
    assert all(f5.X_MIN < p["delta_cost"] < f5.X_MAX for p in plot)
    assert all(math.isfinite(p[k]) for p in plot for k,_,_ in f5.PANELS)
    by = {(r["Difficulty"],r["Configuration"]):r for r in per_diff}
    for p in plot:
        ref = by[(p["difficulty"],"NeuralCAD-Edit")]
        m = by[(p["difficulty"],p["configuration"])]
        for dest, key in (
            ("rel_valid_pct","Valid Rate"), ("rel_chamfer_pct","Chamfer"),
            ("rel_volume_f1_pct","Volume F1"), ("rel_diff_f1_pct","Diff F1"),
        ):
            expected = 100*(float(m[key])/float(ref[key])-1)
            assert abs(p[dest]-expected) < 1e-9
    f5.write_plotdata(plot,output / "Fig5-plot-data.csv")
    f5.plot_2x2(plot,output / "Fig5-five-configurations-e2e")
    plt.close("all")

def main():
    parser = argparse.ArgumentParser(description="Rebuild Table 3 and Figures 4–5.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/r1")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    scores = score_data()
    costs = cost_data()
    per_diff = table_and_difficulty(scores, costs, output)
    build_fig4(scores, output)
    build_fig5(per_diff, output)

if __name__ == "__main__":
    main()
