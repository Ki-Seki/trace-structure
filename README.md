# trace-structure

Audit code and paired trace benchmark tooling for *Post-Hoc Reasoning Trace Structures Do Not Reliably Measure Reasoning Quality*.

## Layout

| Path | Purpose |
| --- | --- |
| `data_construction/` | Builds the 6,554 paired-trace benchmark configs from public upstream datasets |
| `exp_sarl_trace_pairs/` | SARL graph reward on the four trace-pair configs |
| `exp_sarl_prm800k/` | SARL reward on 2,000 controlled PRM800K local substitutions |
| `exp_tda_trace_pairs/` | The-Shape-of-Reasoning TDA features + grouped OOF OLS readers |
| `exp_tda_prm800k/` | TDA features on the same PRM800K substitutions (paper segmentation + matched-step variants) |
| `exp_lcot2tree_trace_pairs/` | LCoT2Tree five-stage annotation (DeepSeek V4 Flash) + GATv2 readers |
| `exp_simple_baselines_trace_pairs/` | Length-only / Length4 / Format5 OLS baselines |
| `exp_embed_mean_trace_pairs/` | Mean-pooled MPNet step-embedding probe (mid-cost content reference) |
| `exp_tda_alignment/` | Reproduces The-Shape-of-Reasoning's Smith-Waterman alignment objective on OpenR1 and tests alignment itself as a correctness proxy |
| `trace_structure_trend/` | Reviewed paper list, inclusion criteria, and corpus validation behind the literature-trend figure |

## Data access during anonymous review

The anonymous code archive is available from this repository's download button.
The prebuilt paired-trace benchmark and experiment outputs are hosted under an
author-linked account, so their original repository identifiers and download links
are withheld from the anonymous view. An anonymous data/output mirror is not yet
available.

Dataset-owner identifiers shown as `[anonymized]` in the anonymous source archive
are redacted placeholders, not working Hugging Face repository names. Running the
experiments requires a separately configured copy of the paired-trace benchmark;
the code archive alone does not include the benchmark or precomputed outputs.
The `data_construction/` scripts retain the public upstream dataset references and
the deterministic benchmark construction rules.

## Running the experiments

Each experiment folder is self-contained:

```bash
bash exp_<name>/run.sh        # starts a tmux session; see printed log path
```

API-backed runs need credentials in the environment: the LCoT2Tree
build uses `DEEPSEEK_API_KEY`.

## Validating the literature-trend corpus

```bash
python trace_structure_trend/generate_trace_structure_trend.py --check
```

Checks the reviewed paper list against the inclusion protocol and refreshes
its manifest (criteria, counts, and input hashes).
