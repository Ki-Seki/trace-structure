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
| `exp_lcot2tree_annotator_robustness/` | GPT-5.4 re-annotation of the leading OpenR1 subset + fixed-reader swap scoring + retraining reproduction check |
| `exp_simple_baselines_trace_pairs/` | Length-only / Length4 / Format5 OLS baselines |
| `exp_supplementary_stats/` | Ordering decompositions, conditional win rates, coverage attrition, collapse-determinism checks; generates the paper's appendix tables |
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

API-backed runs need credentials in the environment: the main LCoT2Tree
build uses `DEEPSEEK_API_KEY`; the annotator-robustness build uses
`OPENAI_API_KEY` (or a repo-root `openai-key` file).

## Regenerating paper tables and figures

```bash
bash exp_supplementary_stats/run.sh      # writes aaai27/tables/*.tex
python aaai27/figures/generate_statistical_figures.py
```

The paper and its supplementary compile with XeLaTeX from `aaai27/`:

```bash
latexmk -xelatex AnonymousSubmission2027   # main paper
latexmk -xelatex TechnicalAppendix         # separate supplementary PDF
```

Per AAAI requirements the technical appendix is a separate,
self-contained PDF; the main text references its tables as fixed labels
(A1--A5), so renumbering there requires touching both files.
