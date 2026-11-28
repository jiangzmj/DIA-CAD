# R1 evaluation data

The results snapshot uses the five-configuration archive assembled on 25 November 2026. The four original score files under [`data/quality_per_case/`](../quality_per_case/) supply the same case-level scores as the original release. The legacy `visual_target_only` and `harness_only` names refer to Visual Hypotheses and Intent-Aware Editing. The [original model index](../result_models_index.csv) covers those four runs.

[Intent-Free Enhanced Editing scores](../quality_per_case/5_intent_free_enhanced_editing_per_case.csv) cover all 48 tasks. The case figure combines the same 48-case score file with the [five-case manifest](fig6-cases.json) and [verified Diff F1 labels](fig6-diff-f1.csv). The manifest links each case to the cached tiles in `images/r1/fig6_tiles/`. A null tile marks a missing prediction.
