# R1 evaluation data

The results snapshot uses the five-configuration archive assembled on 25 November 2026. The four original score files under [`data/quality_per_case/`](../quality_per_case/) supply the same case-level scores as the original release. The legacy `visual_target_only` and `harness_only` names refer to Visual Hypotheses and Intent-Aware Editing. The [original model index](../result_models_index.csv) covers those four runs.

[Intent-Free Enhanced Editing scores](../quality_per_case/5_intent_free_enhanced_editing_per_case.csv) and [usage](../usage/5_intent_free_enhanced_editing_usage.csv) are the archived exports for the fifth run. Its drawing labels combine the same 48-case score file with the [five-case manifest](fig6-cases.json) and [verified Diff F1 labels](fig6-diff-f1.csv). The manifest links each case to the cached tiles in `images/r1/fig6_tiles/`. A null tile marks a missing prediction.

## Cost accounting

[Cost totals by configuration and difficulty](cost/cost-summary.csv), [per-case cost records](cost/per-case-cost.csv), and [stage coverage](cost/stage-usage.csv) document the original four configurations. Figure 5 selects the `end_to_end_provisional` rows and uses observed token costs for Intent-Free Enhanced Editing directly from its usage export.

Visual Hypotheses combines archived S0/S1 usage and CAD-loop usage. The S0/S1 records come from an earlier run. The CAD-loop records include 35 original records and 12 substitutes from the 17 November rerun. Eleven substitutes record a single call from failed rerun cases, and one case has no CAD-loop record. Geometry scores remain sourced from the original run. Intent-Free Enhanced Editing records usage for 41 of 48 cases. The other seven had no recorded usage after ingest failures. Per-task estimates divide the observed cost by 48 overall or 16 within a difficulty group.

The original four-configuration summaries in [`data/derived/`](../derived/) and the original figure directories preserve the earlier results, including the CAD-loop-only Visual Hypotheses cost in the original Fig. 5. The R1 results use the [five-configuration cost and geometry summary](five-group-by-difficulty.csv) and the [R1 Fig. 5 plot data](Fig5-plot-data.csv).
