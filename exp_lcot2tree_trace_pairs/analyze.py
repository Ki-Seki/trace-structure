"""Analyze one LCoT2Tree Trace Pairs result config."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.stats import binomtest, wilcoxon


SUPPORTED_SUBSETS = (
    "openr1-math",
    "acemath-mixed",
    "opencode-reasoning2",
    "general-agentbench",
)
DETERMINISTIC_READERS = ("length-only", "format5")
BOOTSTRAP_SAMPLES = 5_000
BOOTSTRAP_SEED = 42
TIE_TOLERANCE = 1e-12
OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "experiment_outputs"
    / "exp_lcot2tree_trace_pairs"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze LCoT2Tree OOF results.")
    parser.add_argument("--subset", required=True, choices=SUPPORTED_SUBSETS)
    return parser.parse_args()


def read_jsonl(path: Path, subset: str) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Malformed JSON at {path}:{line_number}") from error
            if row.get("dataset", {}).get("config") != subset:
                raise ValueError(f"Config mismatch at {path}:{line_number}")
            group_id = row.get("dataset", {}).get("group_id")
            if not group_id or group_id in seen:
                raise ValueError(
                    f"Missing or duplicate group_id at {path}:{line_number}"
                )
            seen.add(group_id)
            rows.append(row)
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def finite_array(values: list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("Metric array contains non-finite values")
    return array


def sample_distribution(values: np.ndarray) -> dict[str, Any]:
    count = int(values.size)
    if count == 0:
        return {
            "sample_count": 0,
            "sample_mean": None,
            "sample_std": None,
            "sample_median": None,
            "mean_pm_std": None,
        }
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if count >= 2 else None
    return {
        "sample_count": count,
        "sample_mean": mean,
        "sample_std": std,
        "sample_median": float(np.median(values)),
        "mean_pm_std": f"{mean:.6f} +/- {std:.6f}"
        if std is not None
        else f"{mean:.6f} +/- NA",
    }


def bootstrap_distribution(values: np.ndarray) -> dict[str, Any]:
    if values.size == 0:
        return {"bootstrap_mean": None, "bootstrap_se": None, "ci95": [None, None]}
    return {
        "bootstrap_mean": float(values.mean()),
        "bootstrap_se": float(values.std(ddof=1)) if values.size >= 2 else 0.0,
        "ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
    }


def paired_point_summary(
    positive: np.ndarray,
    negative: np.ndarray,
    bootstrap: dict[str, Any],
) -> dict[str, Any]:
    differences = positive - negative
    positive_wins = int(np.sum(differences > TIE_TOLERANCE))
    negative_wins = int(np.sum(differences < -TIE_TOLERANCE))
    ties = int(np.sum(np.abs(differences) <= TIE_TOLERANCE))
    if positive_wins + negative_wins + ties != len(differences):
        raise AssertionError("Pair outcomes do not sum to the cohort size")
    std = float(differences.std(ddof=1)) if len(differences) >= 2 else None
    cohens_dz = float(differences.mean() / std) if std not in (None, 0.0) else None
    non_ties = positive_wins + negative_wins
    sign_p = (
        float(binomtest(positive_wins, non_ties, p=0.5).pvalue) if non_ties else 1.0
    )
    nonzero = differences[np.abs(differences) > TIE_TOLERANCE]
    if nonzero.size:
        test = wilcoxon(nonzero, alternative="two-sided")
        wilcoxon_summary = {
            "nonzero_pairs": int(nonzero.size),
            "statistic": float(test.statistic),
            "two_sided_p_value": float(test.pvalue),
        }
    else:
        wilcoxon_summary = {
            "nonzero_pairs": 0,
            "statistic": 0.0,
            "two_sided_p_value": 1.0,
        }
    return {
        "positive": sample_distribution(positive),
        "negative": sample_distribution(negative),
        "difference": sample_distribution(differences),
        "ordering": {
            "positive_wins": positive_wins,
            "negative_wins": negative_wins,
            "ties": ties,
            "strict_pairwise_accuracy": positive_wins / len(differences),
            "negative_win_rate": negative_wins / len(differences),
            "tie_rate": ties / len(differences),
            "cohens_dz": cohens_dz,
            "exact_sign_test": {
                "non_tied_pairs": non_ties,
                "two_sided_p_value": sign_p,
            },
            "paired_wilcoxon": wilcoxon_summary,
        },
        "bootstrap": bootstrap,
    }


def reader_arrays(
    records: list[dict[str, Any]],
    reader: str,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if reader == "gatv2":
        if seed is None:
            raise ValueError("GATv2 arrays require a seed")
        key = str(seed)
        positive = [
            record["readers"][reader]["seed_scores"][key]["positive_score"]
            for record in records
        ]
        negative = [
            record["readers"][reader]["seed_scores"][key]["negative_score"]
            for record in records
        ]
    else:
        positive = [record["readers"][reader]["positive_score"] for record in records]
        negative = [record["readers"][reader]["negative_score"] for record in records]
    return finite_array(positive), finite_array(negative)


def make_problem_draws(
    records: list[dict[str, Any]], seed: int
) -> tuple[list[list[int]], np.ndarray]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped[record["dataset"]["problem_id"]].append(index)
    groups = [grouped[key] for key in sorted(grouped)]
    rng = np.random.default_rng(seed)
    draws = rng.integers(
        0,
        len(groups),
        size=(BOOTSTRAP_SAMPLES, len(groups)),
        dtype=np.int32,
    )
    return groups, draws


def bootstrap_paired_metrics(
    positive: np.ndarray,
    negative: np.ndarray,
    problem_groups: list[list[int]],
    draws: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray]:
    differences = positive - negative
    per_problem = np.asarray(
        [
            (
                len(indices),
                float(positive[indices].sum()),
                float(negative[indices].sum()),
                float(differences[indices].sum()),
                int(np.sum(differences[indices] > TIE_TOLERANCE)),
                int(np.sum(np.abs(differences[indices]) <= TIE_TOLERANCE)),
            )
            for indices in problem_groups
        ],
        dtype=np.float64,
    )
    estimates = {
        key: np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
        for key in (
            "positive_mean",
            "negative_mean",
            "mean_difference",
            "strict_pairwise_accuracy",
            "tie_rate",
        )
    }
    for start in range(0, BOOTSTRAP_SAMPLES, 100):
        sampled = draws[start : start + 100]
        count = per_problem[sampled, 0].sum(axis=1)
        estimates["positive_mean"][start : start + len(sampled)] = (
            per_problem[sampled, 1].sum(axis=1) / count
        )
        estimates["negative_mean"][start : start + len(sampled)] = (
            per_problem[sampled, 2].sum(axis=1) / count
        )
        estimates["mean_difference"][start : start + len(sampled)] = (
            per_problem[sampled, 3].sum(axis=1) / count
        )
        estimates["strict_pairwise_accuracy"][start : start + len(sampled)] = (
            per_problem[sampled, 4].sum(axis=1) / count
        )
        estimates["tie_rate"][start : start + len(sampled)] = (
            per_problem[sampled, 5].sum(axis=1) / count
        )
    return (
        {key: bootstrap_distribution(value) for key, value in estimates.items()},
        estimates["strict_pairwise_accuracy"],
    )


def summarize_readers(records: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    if not records:
        return {
            "reader_metrics": {},
            "gatv2_seed_variability": None,
            "paired_incremental_validity": None,
        }
    seeds = tuple(
        int(value) for value in records[0]["readers"]["gatv2"]["seed_scores"].keys()
    )
    problem_groups, draws = make_problem_draws(records, seed)
    reader_metrics: dict[str, Any] = {}
    strict_draws: dict[str, np.ndarray] = {}
    for reader in DETERMINISTIC_READERS:
        positive, negative = reader_arrays(records, reader)
        bootstrap, strict = bootstrap_paired_metrics(
            positive, negative, problem_groups, draws
        )
        reader_metrics[reader] = paired_point_summary(positive, negative, bootstrap)
        strict_draws[reader] = strict

    gat_by_seed: dict[str, Any] = {}
    gat_strict: list[np.ndarray] = []
    seed_pairwise_accuracies: list[float] = []
    for gat_seed in seeds:
        positive, negative = reader_arrays(records, "gatv2", gat_seed)
        bootstrap, strict = bootstrap_paired_metrics(
            positive, negative, problem_groups, draws
        )
        summary = paired_point_summary(positive, negative, bootstrap)
        gat_by_seed[str(gat_seed)] = summary
        gat_strict.append(strict)
        seed_pairwise_accuracies.append(
            float(summary["ordering"]["strict_pairwise_accuracy"])
        )
    mean_gat_strict = np.mean(np.vstack(gat_strict), axis=0)
    seed_values = finite_array(seed_pairwise_accuracies)
    reader_metrics["gatv2"] = {
        "by_seed": gat_by_seed,
        "strict_pairwise_accuracy_across_seeds": sample_distribution(seed_values),
        "bootstrap_of_seed_mean_strict_pairwise_accuracy": bootstrap_distribution(
            mean_gat_strict
        ),
    }
    deltas = {}
    point_gat = float(seed_values.mean())
    for baseline in DETERMINISTIC_READERS:
        baseline_point = float(
            reader_metrics[baseline]["ordering"]["strict_pairwise_accuracy"]
        )
        delta_draws = mean_gat_strict - strict_draws[baseline]
        deltas[f"gatv2_minus_{baseline}"] = {
            "strict_pairwise_accuracy_difference": point_gat - baseline_point,
            "bootstrap": bootstrap_distribution(delta_draws),
        }
    return {
        "reader_metrics": reader_metrics,
        "gatv2_seed_variability": {
            "seeds": list(seeds),
            "metric": "strict_pairwise_accuracy",
            "values": seed_pairwise_accuracies,
            "mean_pm_std": sample_distribution(seed_values)["mean_pm_std"],
        },
        "paired_incremental_validity": deltas,
    }


def paired_diagnostic(
    tree_records: list[dict[str, Any]], getter: Callable[[dict[str, Any]], float]
) -> dict[str, Any]:
    positive = finite_array([getter(record["positive"]) for record in tree_records])
    negative = finite_array([getter(record["negative"]) for record in tree_records])
    return {
        "positive": sample_distribution(positive),
        "negative": sample_distribution(negative),
        "difference": sample_distribution(positive - negative),
    }


def construction_summary(tree_records: list[dict[str, Any]]) -> dict[str, Any]:
    traces = [
        record[side] for record in tree_records for side in ("positive", "negative")
    ]
    usage: Counter[str] = Counter()
    total_cost = 0.0
    response_count = 0
    costs_by_group: list[float] = []
    starts: list[datetime] = []
    finishes: list[datetime] = []
    for record in tree_records:
        group_cost = 0.0
        finished = datetime.fromisoformat(record["runtime"]["created_at_utc"])
        started = finished - timedelta(
            seconds=float(record["runtime"]["group_wall_seconds"])
        )
        starts.append(started)
        finishes.append(finished)
        for side in ("positive", "negative"):
            totals = record[side]["api_totals"]
            usage.update(totals["usage"])
            total_cost += float(totals["estimated_cost_cny"])
            group_cost += float(totals["estimated_cost_cny"])
            response_count += int(totals["response_count"])
        costs_by_group.append(group_cost)
    invalid_reasons = Counter(
        error
        for trace in traces
        if trace["status"] != "ok"
        for error in trace.get("errors", [])
    )
    valid_traces = [trace for trace in traces if trace["status"] == "ok"]
    valid_records = [
        record
        for record in tree_records
        if record["positive"]["status"] == "ok" and record["negative"]["status"] == "ok"
    ]
    output = {
        "selected_groups": len(tree_records),
        "trace_count": len(traces),
        "valid_trace_count": len(valid_traces),
        "invalid_trace_count": len(traces) - len(valid_traces),
        "valid_pair_count": len(valid_records),
        "invalid_pair_count": len(tree_records) - len(valid_records),
        "invalid_reasons": dict(sorted(invalid_reasons.items())),
        "api_response_count": response_count,
        "api_usage": dict(usage),
        "estimated_cost_cny": total_cost,
        "estimated_cost_per_group": sample_distribution(finite_array(costs_by_group)),
        "approximate_parallel_wall_seconds": (
            (max(finishes) - min(starts)).total_seconds() if starts else 0.0
        ),
    }
    if valid_records:
        output["tree_diagnostics"] = {
            "thought_count": paired_diagnostic(
                valid_records, lambda trace: trace["thought_count"]
            ),
            "reasoning_token_count": paired_diagnostic(
                valid_records, lambda trace: trace["reasoning_token_count"]
            ),
            "graph_node_count": paired_diagnostic(
                valid_records, lambda trace: trace["tree"]["graph_node_count"]
            ),
            "directed_edge_count": paired_diagnostic(
                valid_records, lambda trace: trace["tree"]["directed_edge_count"]
            ),
        }
    else:
        output["tree_diagnostics"] = {}
    return output


def summarize_partition(
    result_records: list[dict[str, Any]],
    tree_records: list[dict[str, Any]],
    seed: int,
) -> dict[str, Any]:
    eligible = [record for record in result_records if record["cv"]["eligible"]]
    exclusions = Counter(
        reason
        for record in result_records
        if not record["cv"]["eligible"]
        for reason in record["cv"]["exclusion_reasons"]
    )
    return {
        "selected_pair_count": len(result_records),
        "valid_pair_count": len(eligible),
        "invalid_pair_count": len(result_records) - len(eligible),
        "exclusion_reasons": dict(sorted(exclusions.items())),
        "construction": construction_summary(tree_records),
        **summarize_readers(eligible, seed),
    }


def assert_forbidden_keys(value: Any) -> None:
    forbidden = ("a" + "uc", "r" + "oc")
    if isinstance(value, dict):
        for key, nested in value.items():
            lowered = str(key).lower()
            if any(fragment in lowered for fragment in forbidden):
                raise AssertionError(f"Forbidden summary key: {key}")
            assert_forbidden_keys(nested)
    elif isinstance(value, list):
        for nested in value:
            assert_forbidden_keys(nested)


def main() -> None:
    args = parse_args()
    result_path = OUTPUT_DIR / f"results_{args.subset}.jsonl"
    tree_path = OUTPUT_DIR / f"trees_{args.subset}.jsonl"
    summary_path = OUTPUT_DIR / f"summary_{args.subset}.json"
    results = read_jsonl(result_path, args.subset)
    trees = read_jsonl(tree_path, args.subset)
    tree_by_group = {record["dataset"]["group_id"]: record for record in trees}
    if set(tree_by_group) != {record["dataset"]["group_id"] for record in results}:
        raise AssertionError("Tree and result files contain different groups")
    ordered_trees = [tree_by_group[record["dataset"]["group_id"]] for record in results]
    by_source_results: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_source_trees: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result, tree in zip(results, ordered_trees, strict=True):
        source = result["dataset"]["source_subset"]
        by_source_results[source].append(result)
        by_source_trees[source].append(tree)
    summary = {
        "summary_schema_version": "1.0",
        "experiment_id": "lcot2tree_trace_pairs",
        "dataset_config": args.subset,
        "source_files": {
            "trees": str(tree_path.relative_to(tree_path.parents[2])),
            "results": str(result_path.relative_to(result_path.parents[2])),
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "definitions": {
            "readers": ["length-only", "format5", "gatv2"],
            "primary_metric": "strict_same_group_pairwise_accuracy",
            "tie_tolerance": TIE_TOLERANCE,
            "gatv2_primary_aggregation": "mean_and_sample_std_across_five_training_seeds",
            "no_cross_problem_ranking_metric": True,
        },
        "bootstrap": {
            "unit": "problem_id_with_all_model_groups",
            "samples": BOOTSTRAP_SAMPLES,
            "base_seed": BOOTSTRAP_SEED,
            "interval": "percentile_95",
            "bootstrap_se_definition": "sample standard deviation of bootstrap estimates",
        },
        "overall": summarize_partition(results, ordered_trees, BOOTSTRAP_SEED),
        "by_source_subset": {
            source: summarize_partition(
                by_source_results[source],
                by_source_trees[source],
                BOOTSTRAP_SEED + 100 + index,
            )
            for index, source in enumerate(sorted(by_source_results))
        },
    }
    assert_forbidden_keys(summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = summary_path.with_suffix(summary_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    temporary.replace(summary_path)
    print(f"Analyzed {len(results):,} groups")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
