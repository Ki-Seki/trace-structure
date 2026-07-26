# trace-structure

Audit code, paired trace benchmark tooling, and paper source for
*Post-Hoc Reasoning Trace Structures Do Not Reliably Measure Reasoning
Quality*.

## Layout

| Path | Purpose |
| --- | --- |
| `data_construction/` | Builds the 6,554 paired-trace benchmark configs and uploads them to `Ki-Seki/ReasoningTracePairs` |
| `exp_sarl_trace_pairs/` | SARL graph reward on the four trace-pair configs |
| `exp_sarl_prm800k/` | SARL reward on 2,000 controlled PRM800K local substitutions |
| `exp_tda_trace_pairs/` | The-Shape-of-Reasoning TDA features + grouped OOF OLS readers |
| `exp_tda_prm800k/` | TDA features on the same PRM800K substitutions (paper segmentation + matched-step variants) |
| `exp_lcot2tree_trace_pairs/` | LCoT2Tree five-stage annotation (DeepSeek V4 Flash) + GATv2 readers |
| `exp_simple_baselines_trace_pairs/` | Length-only / Length4 / Format5 OLS baselines |
| `exp_embed_mean_trace_pairs/` | Mean-pooled MPNet step-embedding probe (mid-cost content reference) |
| `exp_tda_alignment/` | Reproduces The-Shape-of-Reasoning's Smith-Waterman alignment objective on OpenR1 and tests alignment itself as a correctness proxy |
| `exp_pair_resampling/` | Rebuilds the pairs under alternative SHA-256 salts and re-scores SARL/TDA/baselines for rank stability |
| `aaai27/tables/generate_audit_tables.py` | Computes the supplementary statistics (ordering decompositions, conditional win rates, coverage attrition, collapse-determinism checks) from `experiment_outputs/` and renders every paper table, including the main unified audit matrix |
| `trace_structure_trend/` | Literature-trend figure and the reviewed paper list |
| `aaai27/` | Paper LaTeX source, figures, generated tables, reproducibility checklist |

## Environment

```bash
uv sync            # creates .venv from uv.lock
```

Experiments assume a CUDA GPU for embedding/GAT training and use
`.venv/bin/python` via each folder's `run.sh` (tmux-wrapped, resume-safe).

## Restoring experiment outputs from Hugging Face

All experiment intermediate results are published in the dataset repo
[`Ki-Seki/trace-structure-exp`](https://huggingface.co/datasets/Ki-Seki/trace-structure-exp).
To restore them into the layout the analysis scripts expect:

```bash
.venv/bin/hf download Ki-Seki/trace-structure-exp \
  --repo-type dataset --local-dir experiment_outputs
rm -rf experiment_outputs/.cache
```

Every `results_*.jsonl` row carries a `run_signature`; the experiment
scripts refuse to resume onto outputs whose signature does not match the
code, so a stale download fails loudly instead of mixing configurations.

## Syncing new outputs back to Hugging Face

After a run adds or refreshes files under `experiment_outputs/`:

```bash
.venv/bin/hf upload Ki-Seki/trace-structure-exp experiment_outputs . \
  --repo-type dataset
```

(Requires a write token: `hf auth login`.)

## Running the experiments

Each experiment folder is self-contained:

```bash
bash exp_<name>/run.sh        # starts a tmux session; see printed log path
```

API-backed runs need credentials in the environment: the LCoT2Tree
build uses `DEEPSEEK_API_KEY`.

## Regenerating paper tables and figures

Two generators under `aaai27/` produce every figure and table the
manuscript includes; each writes a manifest with input/output hashes.
The tables generator also owns the supplementary statistics: it reads the
published `experiment_outputs/exp_supplementary_stats/supplementary_stats.json`
when present and recomputes it from the raw per-pair results (a few minutes
of bootstrapping, plus the collapse-determinism assertions) when the file is
missing or `--recompute` is passed.

```bash
python aaai27/tables/generate_audit_tables.py    # writes aaai27/tables/*.tex
python aaai27/figures/generate_statistical_figures.py
```

The paper (`aaai27/AnonymousSubmission2027.tex`) compiles with XeLaTeX
(`latexmk -xelatex AnonymousSubmission2027`). All audit tables currently
live in the main text (draft mode, no length budget); the split into an
AAAI supplementary PDF happens after the trimming pass.
