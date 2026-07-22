"""Supplementary audit statistics computed from the published experiment outputs.

This module re-reads the per-pair result files of the four main experiments and
derives three families of numbers that the main audit table compresses away:

1. Full ordering decompositions. ``PairAcc`` counts a score collision as a
   failure, so a low headline number can mean "wrong direction" or "no
   resolution". For every method and data configuration we therefore report
   wins, losses, ties, the collision-conditional win rate
   ``wins / (wins + losses)``, an exact two-sided sign test, and a
   problem-grouped bootstrap of the conditional rate.
2. Coverage attrition. Every structural method silently drops pairs whose
   traces it cannot process. We report per-side failure counts and an exact
   two-sided binomial test of whether failures are label-symmetric.
3. LCoT2Tree collapse determinism. Exact GAT input collisions are recomputed
   from the published trees and cross-checked against the deterministic
   single-thought criterion: the official split rule produces one thought,
   whose root-only tree has the constant feature vector [0, 0, 0, 0, 1]
   regardless of trace content and regardless of the annotator model.

Everything is written to ``supplementary_stats.json`` plus LaTeX fragments so
that the paper can ``\\input`` the numbers instead of copying them by hand.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from scipy.stats import binomtest


BOOTSTRAP_SAMPLES = 5_000
BOOTSTRAP_SEED = 42
TIE_TOLERANCE = 1e-12
SUBSETS = (
    "openr1-math",
    "acemath-mixed",
    "opencode-reasoning2",
    "general-agentbench",
)
SUBSET_LABELS = {
    "openr1-math": "OpenR1-Math",
    "acemath-mixed": "AceMath",
    "opencode-reasoning2": "OpenCode",
    "general-agentbench": "AgentBench",
}
GATV2_SEEDS = ("42", "43", "44", "45", "46")
REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPO_ROOT / "experiment_outputs"
OUTPUT_DIR = OUTPUT_ROOT / "exp_supplementary_stats"
PAPER_TABLES_DIR = REPO_ROOT / "aaai27" / "tables"
SUMMARY_PATH = OUTPUT_DIR / "supplementary_stats.json"
DECOMPOSITION_TABLE_PATH = OUTPUT_DIR / "table_ordering_decomposition.tex"
ATTRITION_TABLE_PATH = OUTPUT_DIR / "table_coverage_attrition.tex"
TDA_PRM_TABLE_PATH = OUTPUT_DIR / "table_tda_prm800k.tex"
ROBUSTNESS_TABLE_PATH = OUTPUT_DIR / "table_annotator_robustness.tex"


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def bootstrap_conditional(
    problem_ids: list[str],
    outcomes: np.ndarray,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Bootstrap strict accuracy and conditional win over problem groups.

    ``outcomes`` holds one row per pair: (win, loss, tie) as 0/1 floats. For
    GATv2 the row entries are seed-averaged fractions instead of indicators,
    which matches the paper's seed-mean-then-bootstrap convention.
    """
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, problem in enumerate(problem_ids):
        grouped[problem].append(index)
    problems = list(grouped)
    per_problem = np.zeros((len(problems), 4), dtype=np.float64)
    for row, problem in enumerate(problems):
        indices = grouped[problem]
        per_problem[row, 0] = len(indices)
        per_problem[row, 1:] = outcomes[indices].sum(axis=0)
    rng = np.random.default_rng(seed)
    strict = np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
    conditional = np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
    batch = 200
    for start in range(0, BOOTSTRAP_SAMPLES, batch):
        stop = min(start + batch, BOOTSTRAP_SAMPLES)
        sampled = rng.integers(
            0, len(problems), size=(stop - start, len(problems)), dtype=np.int32
        )
        counts = per_problem[:, 0][sampled].sum(axis=1)
        wins = per_problem[:, 1][sampled].sum(axis=1)
        losses = per_problem[:, 2][sampled].sum(axis=1)
        strict[start:stop] = wins / counts
        non_tie = wins + losses
        conditional[start:stop] = np.where(
            non_tie > 0, wins / np.maximum(non_tie, 1e-9), np.nan
        )
    conditional = conditional[np.isfinite(conditional)]

    def stats(values: np.ndarray) -> dict[str, Any]:
        return {
            "bootstrap_mean": float(values.mean()),
            "bootstrap_se": float(values.std(ddof=1)),
            "ci95": [
                float(np.quantile(values, 0.025)),
                float(np.quantile(values, 0.975)),
            ],
        }

    return {
        "strict_pairwise_accuracy": stats(strict),
        "non_tie_conditional_win_rate": stats(conditional),
    }


def decomposition_entry(
    problem_ids: list[str],
    differences: np.ndarray,
    seed_fractions: np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize one reader's paired differences.

    With ``seed_fractions`` (rows of seed-averaged win/loss/tie fractions),
    integer counts come from majority-free seed averaging and the sign test is
    skipped, mirroring how the GATv2 metrics average five training seeds.
    """
    if seed_fractions is not None:
        outcomes = seed_fractions
        wins = float(outcomes[:, 0].sum())
        losses = float(outcomes[:, 1].sum())
        ties = float(outcomes[:, 2].sum())
        sign_test = None
    else:
        win_mask = differences > TIE_TOLERANCE
        loss_mask = differences < -TIE_TOLERANCE
        tie_mask = np.abs(differences) <= TIE_TOLERANCE
        outcomes = np.stack(
            [win_mask, loss_mask, tie_mask], axis=1
        ).astype(np.float64)
        wins = int(win_mask.sum())
        losses = int(loss_mask.sum())
        ties = int(tie_mask.sum())
        non_tie = wins + losses
        sign_test = {
            "non_tied_pairs": non_tie,
            "two_sided_p_value": (
                float(binomtest(wins, non_tie, p=0.5).pvalue) if non_tie else 1.0
            ),
        }
    count = len(problem_ids)
    non_tie_total = wins + losses
    return {
        "pair_count": count,
        "positive_wins": wins,
        "negative_wins": losses,
        "ties": ties,
        "strict_pairwise_accuracy": wins / count,
        "tie_rate": ties / count,
        "non_tie_conditional_win_rate": (
            wins / non_tie_total if non_tie_total else None
        ),
        "exact_sign_test": sign_test,
        "bootstrap": bootstrap_conditional(problem_ids, outcomes),
    }


def sarl_decomposition(subset: str) -> dict[str, Any]:
    path = OUTPUT_ROOT / "exp_sarl_trace_pairs" / f"results_{subset}.jsonl"
    problem_ids: list[str] = []
    differences: list[float] = []
    for record in iter_jsonl(path):
        if (
            record["positive"]["status"] == "ok"
            and record["negative"]["status"] == "ok"
        ):
            problem_ids.append(record["dataset"]["problem_id"])
            differences.append(
                float(record["positive"]["score"])
                - float(record["negative"]["score"])
            )
    return decomposition_entry(problem_ids, np.asarray(differences))


def tda_decomposition(subset: str, reader: str) -> dict[str, Any]:
    path = OUTPUT_ROOT / "exp_tda_trace_pairs" / f"results_{subset}.jsonl"
    problem_ids: list[str] = []
    differences: list[float] = []
    for record in iter_jsonl(path):
        if record["cv"]["eligible"]:
            problem_ids.append(record["dataset"]["problem_id"])
            differences.append(float(record["readers"][reader]["difference"]))
    return decomposition_entry(problem_ids, np.asarray(differences))


def lcot2tree_decomposition(subset: str) -> dict[str, Any]:
    path = OUTPUT_ROOT / "exp_lcot2tree_trace_pairs" / f"results_{subset}.jsonl"
    problem_ids: list[str] = []
    fractions: list[list[float]] = []
    for record in iter_jsonl(path):
        if not record["cv"]["eligible"]:
            continue
        problem_ids.append(record["dataset"]["problem_id"])
        wins = losses = ties = 0.0
        for seed in GATV2_SEEDS:
            diff = float(
                record["readers"]["gatv2"]["seed_scores"][seed]["difference"]
            )
            if diff > TIE_TOLERANCE:
                wins += 1.0
            elif diff < -TIE_TOLERANCE:
                losses += 1.0
            else:
                ties += 1.0
        seeds = float(len(GATV2_SEEDS))
        fractions.append([wins / seeds, losses / seeds, ties / seeds])
    outcomes = np.asarray(fractions, dtype=np.float64)
    return decomposition_entry(problem_ids, np.zeros(len(problem_ids)), outcomes)


def baseline_decomposition(subset: str, reader: str) -> dict[str, Any]:
    path = (
        OUTPUT_ROOT
        / "exp_simple_baselines_trace_pairs"
        / f"results_{subset}.jsonl"
    )
    problem_ids: list[str] = []
    differences: list[float] = []
    for record in iter_jsonl(path):
        if record.get("record_type") != "pair_prediction":
            continue
        problem_ids.append(record["problem_id"])
        differences.append(
            float(record["positive"]["oof_scores"][reader])
            - float(record["negative"]["oof_scores"][reader])
        )
    return decomposition_entry(problem_ids, np.asarray(differences))


def sarl_prm800k_decomposition() -> dict[str, Any]:
    path = OUTPUT_ROOT / "exp_sarl_prm800k" / "results.jsonl"
    problem_ids: list[str] = []
    differences: list[float] = []
    for record in iter_jsonl(path):
        problem_ids.append(record["source"]["question_id"])
        differences.append(float(record["candidate_pair"]["score_difference"]))
    return decomposition_entry(problem_ids, np.asarray(differences))


def label_asymmetry(positive_failures: int, negative_failures: int) -> dict[str, Any]:
    total = positive_failures + negative_failures
    return {
        "positive_trace_failures": positive_failures,
        "negative_trace_failures": negative_failures,
        "two_sided_binomial_p_value": (
            float(binomtest(positive_failures, total, p=0.5).pvalue)
            if total
            else 1.0
        ),
    }


def sarl_attrition(subset: str) -> dict[str, Any]:
    path = OUTPUT_ROOT / "exp_sarl_trace_pairs" / f"results_{subset}.jsonl"
    selected = valid = 0
    failures = {"positive": 0, "negative": 0}
    reasons: Counter[str] = Counter()
    for record in iter_jsonl(path):
        selected += 1
        ok = True
        for side in ("positive", "negative"):
            status = record[side]["status"]
            if status != "ok":
                ok = False
                failures[side] += 1
                reasons[f"{side}_{status}"] += 1
        valid += int(ok)
    return {
        "selected_pairs": selected,
        "valid_pairs": valid,
        "excluded_pairs": selected - valid,
        "exclusion_reasons": dict(reasons),
        "label_asymmetry": label_asymmetry(
            failures["positive"], failures["negative"]
        ),
    }


def tda_attrition(subset: str) -> dict[str, Any]:
    path = OUTPUT_ROOT / "exp_tda_trace_pairs" / f"results_{subset}.jsonl"
    selected = valid = 0
    failures = {"positive": 0, "negative": 0}
    reasons: Counter[str] = Counter()
    for record in iter_jsonl(path):
        selected += 1
        if record["cv"]["eligible"]:
            valid += 1
            continue
        for reason in record["cv"]["exclusion_reasons"]:
            reasons[reason] += 1
            side = reason.split("_", 1)[0]
            if side in failures:
                failures[side] += 1
    return {
        "selected_pairs": selected,
        "valid_pairs": valid,
        "excluded_pairs": selected - valid,
        "exclusion_reasons": dict(reasons),
        "label_asymmetry": label_asymmetry(
            failures["positive"], failures["negative"]
        ),
    }


def lcot2tree_attrition(subset: str) -> dict[str, Any]:
    path = OUTPUT_ROOT / "exp_lcot2tree_trace_pairs" / f"trees_{subset}.jsonl"
    selected = valid = 0
    failures = {"positive": 0, "negative": 0}
    reasons: Counter[str] = Counter()
    for record in iter_jsonl(path):
        selected += 1
        ok = True
        for side in ("positive", "negative"):
            if record[side]["status"] != "ok":
                ok = False
                failures[side] += 1
                for error in record[side]["errors"][:1]:
                    reasons[f"{side}_{error.split(':', 1)[0]}"] += 1
        valid += int(ok)
    return {
        "selected_pairs": selected,
        "valid_pairs": valid,
        "excluded_pairs": selected - valid,
        "exclusion_reasons": dict(reasons),
        "label_asymmetry": label_asymmetry(
            failures["positive"], failures["negative"]
        ),
    }


ROOT_FEATURE_VECTOR = [0.0, 0.0, 0.0, 0.0, 1.0]


def gat_input_signature(trace: dict[str, Any]) -> str:
    """Serialize exactly the fields the GATv2 reader consumes."""
    tree = trace["tree"]
    nodes = [
        [float(value) for value in node["features"]]
        for node in tree["graph_nodes_postorder"]
    ]
    edges = [
        [int(edge["source"]), int(edge["target"]), int(edge["edge_feature"])]
        for edge in tree["graph_edges"]
    ]
    return json.dumps({"nodes": nodes, "edges": edges}, separators=(",", ":"))


def lcot2tree_collapse(subset: str) -> dict[str, Any]:
    path = OUTPUT_ROOT / "exp_lcot2tree_trace_pairs" / f"trees_{subset}.jsonl"
    valid = 0
    identical_inputs = 0
    both_single_thought = 0
    identical_but_not_single = 0
    single_thought_traces = 0
    single_thought_root_feature_ok = 0
    trace_count = 0
    thought_counts: list[int] = []
    for record in iter_jsonl(path):
        positive, negative = record["positive"], record["negative"]
        if positive["status"] != "ok" or negative["status"] != "ok":
            continue
        valid += 1
        for trace in (positive, negative):
            trace_count += 1
            thought_counts.append(int(trace["thought_count"]))
            if trace["thought_count"] == 1:
                single_thought_traces += 1
                nodes = trace["tree"]["graph_nodes_postorder"]
                if (
                    len(nodes) == 1
                    and [float(v) for v in nodes[0]["features"]]
                    == ROOT_FEATURE_VECTOR
                    and not trace["tree"]["graph_edges"]
                ):
                    single_thought_root_feature_ok += 1
        same_input = gat_input_signature(positive) == gat_input_signature(negative)
        both_single = (
            positive["thought_count"] == 1 and negative["thought_count"] == 1
        )
        identical_inputs += int(same_input)
        both_single_thought += int(both_single)
        identical_but_not_single += int(same_input and not both_single)
    counts = np.asarray(thought_counts, dtype=np.float64)
    return {
        "valid_pairs": valid,
        "identical_gat_input_pairs": identical_inputs,
        "both_single_thought_pairs": both_single_thought,
        "identical_but_not_both_single_thought_pairs": identical_but_not_single,
        "single_thought_traces": single_thought_traces,
        "single_thought_traces_with_constant_root_input": (
            single_thought_root_feature_ok
        ),
        "valid_trace_count": trace_count,
        "thought_count_median": float(np.median(counts)) if counts.size else None,
        "thought_count_mean": float(counts.mean()) if counts.size else None,
    }


def incremental_validity() -> dict[str, Any]:
    """Copy the already-published incremental comparisons into one block."""
    output: dict[str, Any] = {}
    for subset in SUBSETS:
        entry: dict[str, Any] = {}
        tda_summary = json.loads(
            (
                OUTPUT_ROOT / "exp_tda_trace_pairs" / f"summary_{subset}.json"
            ).read_text(encoding="utf-8")
        )
        entry["tda28_plus_format5_minus_format5"] = tda_summary["overall"][
            "incremental_validity"
        ]
        lco_summary = json.loads(
            (
                OUTPUT_ROOT / "exp_lcot2tree_trace_pairs" / f"summary_{subset}.json"
            ).read_text(encoding="utf-8")
        )
        entry.update(lco_summary["overall"]["paired_incremental_validity"])
        output[subset] = entry
    return output


def format_rate(value: float | None) -> str:
    return "--" if value is None else f"{100.0 * value:.1f}"


def format_p(value: float | None) -> str:
    if value is None:
        return "--"
    if value < 0.001:
        return "$<$0.001"
    return f"{value:.3f}"


def decomposition_row(name: str, entry: dict[str, Any]) -> str:
    conditional = entry["bootstrap"]["non_tie_conditional_win_rate"]
    sign = entry["exact_sign_test"]
    wins = entry["positive_wins"]
    losses = entry["negative_wins"]
    ties = entry["ties"]
    if isinstance(wins, float):
        counts = f"{wins:.1f} / {losses:.1f} / {ties:.1f}"
    else:
        counts = f"{wins:,} / {losses:,} / {ties:,}"
    return (
        f"{name} & {counts} & "
        f"{format_rate(entry['strict_pairwise_accuracy'])} & "
        f"{format_rate(entry['tie_rate'])} & "
        f"{format_rate(entry['non_tie_conditional_win_rate'])}"
        f"{{\\scriptsize$\\,\\pm\\,${format_rate(conditional['bootstrap_se'])}}} & "
        f"{format_p(sign['two_sided_p_value'] if sign else None)} \\\\"
    )


def write_decomposition_table(decomposition: dict[str, Any]) -> None:
    lines = [
        "% Auto-generated by exp_supplementary_stats/compute.py; do not edit.",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{Config} & \\textbf{Win/Loss/Tie} & "
        "\\textbf{PairAcc} & \\textbf{Collision} & "
        "\\textbf{Cond.\\ win} & \\textbf{Sign $p$} \\\\",
        "\\midrule",
    ]
    for method in ("SARL", "TDA", "LCoT2Tree", "Format5"):
        for subset in SUBSETS:
            entry = decomposition[method][subset]
            row = decomposition_row(SUBSET_LABELS[subset], entry)
            lines.append(f"{method} & {row}")
        if method == "SARL":
            entry = decomposition[method]["prm800k_local_substitution"]
            lines.append(f"{method} & {decomposition_row('PRM800K subst.', entry)}")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    DECOMPOSITION_TABLE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_attrition_table(attrition: dict[str, Any]) -> None:
    lines = [
        "% Auto-generated by exp_supplementary_stats/compute.py; do not edit.",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{Config} & \\textbf{Valid/Selected} & "
        "\\textbf{Fail$^{+}$} & \\textbf{Fail$^{-}$} & \\textbf{Binom.\\ $p$} \\\\",
        "\\midrule",
    ]
    for method in ("SARL", "TDA", "LCoT2Tree"):
        for subset in SUBSETS:
            entry = attrition[method][subset]
            asymmetry = entry["label_asymmetry"]
            lines.append(
                f"{method} & {SUBSET_LABELS[subset]} & "
                f"{entry['valid_pairs']:,}/{entry['selected_pairs']:,} & "
                f"{asymmetry['positive_trace_failures']} & "
                f"{asymmetry['negative_trace_failures']} & "
                f"{format_p(asymmetry['two_sided_binomial_p_value'])} \\\\"
            )
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    ATTRITION_TABLE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


TDA_PRM_VARIANT_LABELS = {
    "paper_segmentation": "Paper segmentation",
    "prm_steps": "Matched PRM800K steps",
}
TDA_PRM_READER_LABELS = {
    "tda28": "tda28",
    "tda28_plus_format5": "tda28+Format5",
    "length4": "Length4",
    "format5": "Format5",
}


def write_tda_prm800k_table() -> bool:
    summary_path = OUTPUT_ROOT / "exp_tda_prm800k" / "summary.json"
    if not summary_path.exists():
        print(f"Skipping TDA PRM800K table; missing {summary_path}")
        return False
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    lines = [
        "% Auto-generated by exp_supplementary_stats/compute.py; do not edit.",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "\\textbf{Representation} & \\textbf{Reader} & \\textbf{PairAcc} & "
        "\\textbf{Collision} & \\textbf{Cond.\\ win} & \\textbf{Sign $p$} \\\\",
        "\\midrule",
    ]
    for variant, block in summary["variants"].items():
        identity = block["pairwise_identity"]
        for reader in ("tda28", "tda28_plus_format5", "length4", "format5"):
            metrics = block["reader_metrics"][reader]["ordering"]
            bootstrap = block["reader_metrics"][reader]["bootstrap"]
            accuracy_se = bootstrap["strict_pairwise_accuracy"]["bootstrap_se"]
            lines.append(
                f"{TDA_PRM_VARIANT_LABELS[variant]} & "
                f"{TDA_PRM_READER_LABELS[reader]} & "
                f"{format_rate(metrics['strict_pairwise_accuracy'])}"
                f"{{\\scriptsize$\\,\\pm\\,${format_rate(accuracy_se)}}} & "
                f"{format_rate(metrics['tie_rate'])} & "
                f"{format_rate(metrics['non_tie_conditional_win_rate'])} & "
                f"{format_p(metrics['exact_sign_test']['two_sided_p_value'])} \\\\"
            )
        lines.append(
            "\\multicolumn{6}{l}{\\scriptsize valid pairs: "
            f"{block['valid_pair_count']:,}; equal step counts: "
            f"{format_rate(identity['step_count_equal_rate'])}\\%; equal "
            f"\\texttt{{h0\\_count}}: "
            f"{format_rate(identity['h0_count_equal_rate'])}\\%}} \\\\"
        )
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    TDA_PRM_TABLE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def write_annotator_robustness_table() -> bool:
    summary_path = (
        OUTPUT_ROOT / "exp_lcot2tree_annotator_robustness" / "summary.json"
    )
    if not summary_path.exists():
        print(f"Skipping annotator robustness table; missing {summary_path}")
        return False
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    swap = summary["fixed_reader_swap"]
    reproduction = summary["reproduction_of_published_scores"]
    subset = summary["subset"]
    lines = [
        "% Auto-generated by exp_supplementary_stats/compute.py; do not edit.",
        "\\begin{tabular}{lcc}",
        "\\toprule",
        " & \\textbf{DeepSeek V4 Flash trees} & \\textbf{GPT-5.4 trees} \\\\",
        "\\midrule",
    ]
    reference = swap["reference_trees"]["strict_pairwise_accuracy"]
    swapped = swap["swapped_trees"]["strict_pairwise_accuracy"]
    lines.append(
        "Fixed-reader PairAcc (\\%) & "
        f"{format_rate(reference['sample_value'])}"
        f"{{\\scriptsize$\\,\\pm\\,${format_rate(reference['bootstrap_se'])}}} & "
        f"{format_rate(swapped['sample_value'])}"
        f"{{\\scriptsize$\\,\\pm\\,${format_rate(swapped['bootstrap_se'])}}} \\\\"
    )
    shape = summary["tree_shape_agreement"]["graph_node_count"]
    lines.append(
        "Graph node count (mean) & "
        f"{shape['reference_mean']:.1f} & {shape['swapped_mean']:.1f} \\\\"
    )
    paired = swap["paired_difference"]
    format5 = swap["format5_same_groups"]
    lines.append("\\midrule")
    lines.append(
        f"\\multicolumn{{3}}{{l}}{{\\scriptsize Same {subset['comparison_pairs']} "
        "pairs. Paired difference (GPT-5.4 $-$ DeepSeek): "
        f"$+{100.0 * paired['sample_value']:.1f}$ pp, 95\\% CI "
        f"$[{100.0 * paired['ci95'][0]:.1f}, {100.0 * paired['ci95'][1]:.1f}]$; "
        "Format5 on the same pairs: "
        f"{format_rate(format5['strict_pairwise_accuracy'])}\\%}} \\\\"
    )
    lines.append(
        "\\multicolumn{3}{l}{\\scriptsize Retraining reproduction: published "
        f"PairAcc {format_rate(reproduction['published_strict_pairwise_accuracy'])}\\% "
        f"vs.\\ retrained {format_rate(reproduction['retrained_strict_pairwise_accuracy'])}\\%; "
        f"sign agreement {format_rate(reproduction['sign_agreement_rate'])}\\%; "
        f"difference correlation $r={reproduction['difference_pearson_r']:.3f}$}} \\\\"
    )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    ROBUSTNESS_TABLE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def mirror_paper_tables() -> None:
    PAPER_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    for path in (
        DECOMPOSITION_TABLE_PATH,
        ATTRITION_TABLE_PATH,
        TDA_PRM_TABLE_PATH,
        ROBUSTNESS_TABLE_PATH,
    ):
        if path.exists():
            target = PAPER_TABLES_DIR / path.name
            target.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"Mirrored {target}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    decomposition: dict[str, Any] = {
        "SARL": {},
        "TDA": {},
        "LCoT2Tree": {},
        "Format5": {},
    }
    attrition: dict[str, Any] = {"SARL": {}, "TDA": {}, "LCoT2Tree": {}}
    collapse: dict[str, Any] = {}
    for subset in SUBSETS:
        print(f"Processing {subset}", flush=True)
        decomposition["SARL"][subset] = sarl_decomposition(subset)
        decomposition["TDA"][subset] = tda_decomposition(subset, "tda28")
        decomposition["LCoT2Tree"][subset] = lcot2tree_decomposition(subset)
        decomposition["Format5"][subset] = baseline_decomposition(subset, "format5")
        attrition["SARL"][subset] = sarl_attrition(subset)
        attrition["TDA"][subset] = tda_attrition(subset)
        attrition["LCoT2Tree"][subset] = lcot2tree_attrition(subset)
        collapse[subset] = lcot2tree_collapse(subset)
    print("Processing PRM800K local substitution", flush=True)
    decomposition["SARL"]["prm800k_local_substitution"] = (
        sarl_prm800k_decomposition()
    )

    summary = {
        "summary_schema_version": "1.0",
        "experiment_id": "supplementary_stats",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "bootstrap": {
            "unit": "problem_id_group",
            "samples": BOOTSTRAP_SAMPLES,
            "base_seed": BOOTSTRAP_SEED,
            "interval": "percentile_95",
        },
        "definitions": {
            "tie_tolerance": TIE_TOLERANCE,
            "non_tie_conditional_win_rate": "wins / (wins + losses)",
            "gatv2_convention": (
                "per-pair win/loss/tie fractions averaged over five training "
                "seeds before bootstrap, matching the main table"
            ),
            "collapse_criterion": (
                "a trace whose official deterministic thought split returns a "
                "single thought always yields the root-only tree with node "
                "features [0, 0, 0, 0, 1] and no edges, independent of the "
                "annotator model"
            ),
        },
        "ordering_decomposition": decomposition,
        "coverage_attrition": attrition,
        "lcot2tree_collapse_determinism": collapse,
        "incremental_validity": incremental_validity(),
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_decomposition_table(decomposition)
    write_attrition_table(attrition)
    write_tda_prm800k_table()
    write_annotator_robustness_table()
    mirror_paper_tables()
    for subset in SUBSETS:
        entry = collapse[subset]
        assert (
            entry["identical_but_not_both_single_thought_pairs"] == 0
        ), f"Non-single-thought input collision found in {subset}"
        assert (
            entry["single_thought_traces"]
            == entry["single_thought_traces_with_constant_root_input"]
        ), f"Single-thought trace without constant root input in {subset}"
    print(f"Wrote {SUMMARY_PATH}")
    print(f"Wrote {DECOMPOSITION_TABLE_PATH}")
    print(f"Wrote {ATTRITION_TABLE_PATH}")


if __name__ == "__main__":
    main()
