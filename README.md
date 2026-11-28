# DIA-CAD

Design-Intent-Aware CAD editing: predicted visual targets, explicit design intent, and a state-driven CadQuery harness.

This repository contains the DIA-CAD implementation and the revised paper's five-configuration evaluation on 48 neuralCAD-Edit tasks.

## What DIA-CAD does

Given `input.step` and an edit `description.txt`, the pipeline:

1. Builds input context (orientation and CAD views) — prompts `s0_*`
2. Predicts post-edit visual hypotheses — prompts `s1_*`
3. Formulates structured design intent — prompts `s2_*`
4. Edits CAD with a state-driven harness, executes CadQuery, and checks the result — `src/harness/pipeline/edit_harness/`, prompts `s3_*` / `s4_*`

Entry point: `PYTHONPATH=src python -m harness.pipeline`. Settings live in `config.yaml`; prompt templates in `workspace/prompts/cad_edit/`.

## Experimental conditions

The five configurations use the same 48 official neuralCAD-Edit tasks (16 Easy, 16 Medium, 16 Hard). The reported scores use the archived evaluation runs. The runtime in this repository implements DIA-CAD. The Intent-Free Enhanced Editing run used the direct editing mode (`no_intent`) and shared verification profile (`shared`) in the experimental harness.

| Configuration | Visual target images | Structured design intent | Enhanced editing harness |
|---|---|---|---|
| NeuralCAD-Edit | No | No | No |
| Visual Hypotheses | Yes | No | No |
| Intent-Free Enhanced Editing | Yes | No | Yes |
| Intent-Aware Editing | No | Yes | Yes |
| DIA-CAD | Yes | Yes | Yes |

## Reported results

The revised evaluation reports normalized Chamfer Similarity, Volume F1, and Diff F1 over all 48 assigned tasks. A missing prediction scores zero. The archived CSVs contain the computed scores. Recomputing the geometric metrics requires the source, ground-truth, and predicted meshes.

| Configuration | Valid outputs | Chamfer Similarity | Volume F1 | Diff F1 |
|---|---:|---:|---:|---:|
| NeuralCAD-Edit | 39/48 (81.3%) | 0.793 | 0.721 | 0.326 |
| Visual Hypotheses | 43/48 (89.6%) | 0.874 | 0.796 | 0.321 |
| Intent-Free Enhanced Editing | 38/48 (79.2%) | 0.779 | 0.725 | 0.293 |
| Intent-Aware Editing | 42/48 (87.5%) | 0.859 | 0.808 | 0.328 |
| DIA-CAD | 46/48 (95.8%) | 0.942 | 0.885 | 0.354 |

[Table 3 CSV](data/r1/Table3-five-configurations.csv) · [Per-task scores](data/quality_per_case/) · [Per-task usage](data/usage/) · [Data and cost provenance](data/r1/README.md)

### Figure 4 · Performance across task difficulty

![Figure 4. CAD editing performance across task difficulty](images/r1/Fig4-five-configurations.png)

[PDF](images/r1/Fig4-five-configurations.pdf) · [SVG](images/r1/Fig4-five-configurations.svg) · [Group statistics](data/r1/Fig4-group-stats.csv)

### Figure 5 · Performance gains versus additional inference cost

The figure compares each configuration with NeuralCAD-Edit within the same difficulty level. The cost axis uses recorded token usage at $5 per million input tokens and $30 per million output tokens. The estimate divides the observed cost by all assigned tasks, including tasks with missing usage.

For Visual Hypotheses, the cost includes archived S0/S1 usage, 35 archived CAD-loop records, and 12 CAD-loop records from the 17 November rerun. Eleven of the 12 added records are single calls from failed rerun cases. One CAD-loop record is still missing. The geometry scores use the original Visual Hypotheses run. The Intent-Free Enhanced Editing cost archive contains usage for 41 of 48 tasks.

![Figure 5. Relative performance gains versus additional inference cost](images/r1/Fig5-five-configurations-e2e.png)

[PDF](images/r1/Fig5-five-configurations-e2e.pdf) · [SVG](images/r1/Fig5-five-configurations-e2e.svg) · [Plot data](data/r1/Fig5-plot-data.csv)

### Figure 6 · Representative editing cases

![Figure 6. Representative CAD editing cases across five configurations](images/r1/Fig6-five-configurations.png)

[PDF](images/r1/Fig6-five-configurations.pdf) · [Case metadata](data/r1/fig6-cases.json) · [Diff F1 labels](data/r1/fig6-diff-f1.csv)

### Rebuild Table 3 and Figures 4–6

From the repository root, run the following commands with Python 3.10 or later. The builders use archived scores, usage summaries, and rendered tiles. They write to `artifacts/r1/` by default. Use Arial to match the Fig. 4–5 typography in the published images.

```bash
python -m pip install -r scripts/requirements.txt
python scripts/build_five_group_figures.py
python scripts/build_fig6.py
```

## Setup

Python 3.10+, then:

```bash
python -m pip install -r requirements.txt
```

Create a local `.env` (do not commit it or OAuth files):

```dotenv
DEFAULT_PROVIDER=chatgpt_oauth
CHATGPT_AUTH_PATH=
CHATGPT_MODEL=gpt-5.6-sol
CHATGPT_REASONING_EFFORT=medium
```

For an OpenAI-compatible API instead:

```dotenv
DEFAULT_PROVIDER=openai_compat
OPENAI_API_KEY=
OPENAI_BASE_URL=
MODEL_ID=gpt-5.6
```

## Run DIA-CAD

Place competition cases under `input/` (not in this repository):

```text
input/
├── easy_001/
│   ├── input.step
│   └── description.txt
├── medium_001/
└── hard_001/
```

List cases:

```bash
PYTHONPATH=src python -m harness.pipeline --batch --inputs-dir input --list-cases
```

One case:

```bash
PYTHONPATH=src python -m harness.pipeline \
  --input input/easy_001/input.step \
  --description input/easy_001/description.txt \
  --run-id easy_001
```

Batch:

```bash
PYTHONPATH=src python -m harness.pipeline --batch --inputs-dir input --run-id evaluation
```

Offline wiring check (no live model or image APIs):

```bash
PYTHONPATH=src python -m harness.pipeline \
  --input input/easy_001/input.step \
  --description input/easy_001/description.txt \
  --run-id offline_test \
  --stub --stub-media
```

Default artifacts: `workspace/artifacts/<run-id>/`

```text
01_input/          Copied input STEP and description
02_views/          Input model renders
03_target_render/  Target reference renders
04_structure/      Structured edit data
05_code/           Generated CadQuery code and feature probe
06_output/         output.step and output.stl
07_result_verify/  Output renders and verification files
08_harness/        Iteration history and final report
manifest.json
usage.csv
```

`config.yaml` is the DIA-CAD runtime file (not experiment scores). It sets:

- **provider / network** — ChatGPT OAuth vs OpenAI-compatible API, model (`gpt-5.6-sol`), reasoning effort, proxy
- **agent / context / tools** — iteration limits, message budget, HTTP/bash caps
- **pipeline** — input/artifact paths, view size, S1/S3/result-QC retries, whether to use the state-driven edit harness
- **feature_probe** — OCP facts plus optional Palmetto (`PALMETTO_ENGINE_PATH` or `pipeline.feature_probe.palmetto_engine_path`)
- **harness** — edit rounds, code repairs, MLLM/view search limits, and geometric QC gates (silhouette IoU, preservation, no-op detection)

Prompt text is not in this file; it stays under `workspace/prompts/cad_edit/`.

## Layout

```
config.yaml              Pipeline settings
src/harness/             DIA-CAD implementation
workspace/prompts/       Stage prompts
data/                    Archived scores, usage, and R1 plotting data
images/r1/               Revised Figures 4–6 and cached render tiles
scripts/                 Table and figure builders
requirements.txt
LICENSE
```

## License

MIT. See `LICENSE`.
