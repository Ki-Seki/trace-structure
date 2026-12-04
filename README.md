# trace-structure

Code for the AAAI 2027 paper *Post-Hoc Reasoning Trace Structures Do Not Reliably Measure Reasoning Quality*: the audit experiments and the tooling that builds the paired-trace benchmark.

- Benchmark: [`Ki-Seki/ReasoningTracePairs`](https://huggingface.co/datasets/Ki-Seki/ReasoningTracePairs)
- Experiment outputs: [`Ki-Seki/trace-structure-exp`](https://huggingface.co/datasets/Ki-Seki/trace-structure-exp)
- Supplementary document (Tables A1 and A2 cited in the paper): [`AuthorKit27/SupplementaryDocument.pdf`](AuthorKit27/SupplementaryDocument.pdf)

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
| `trace_structure_trend/` | Reviewed paper list, inclusion criteria, and corpus validation behind the literature-trend figure |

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

The annotator robustness experiment in `exp_lcot2tree_annotator_robustness/`
uses `OPENAI_API_KEY` to rebuild trees with GPT-5.4 for the first 150 OpenR1-Math
problem groups. It compares those trees with the original DeepSeek V4 Flash
trees on shared pairs using the same trained readers. The reference trees
and scores come from `experiment_outputs/exp_lcot2tree_trace_pairs/`.

## Validating the literature-trend corpus

```bash
python trace_structure_trend/generate_trace_structure_trend.py --check
```

Checks the reviewed paper list against the inclusion protocol and refreshes
its manifest (criteria, counts, and input hashes).

## License

The code is released under the [MIT License](LICENSE). It does not cover the
paper sources and the AAAI author kit in `AuthorKit27/`. The benchmark
configurations are derived from existing datasets and follow their licenses;
see the dataset card.
