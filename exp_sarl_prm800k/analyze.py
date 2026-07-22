"""Analyze PRM800K SARL results without rerunning embeddings or graph scoring."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon


EXPERIMENT_ID = "sarl_prm800k"
BOOTSTRAP_SAMPLES = 5_000
BOOTSTRAP_SEED = 42
TIE_TOLERANCE = 1e-12
SCORE_FIELDS = (
    "score",
    "local_contribution",
    "global_contribution",
)
CLUSTER_CHANGE_POINTS = (9, 16, 25)
OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "experiment_outputs"
    / "exp_sarl_prm800k"
)
RESULT_PATH = OUTPUT_DIR / "results.jsonl"
SUMMARY_PATH = OUTPUT_DIR / "summary.json"


def finite_float(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite numeric value: {value}")
    return number


def validate_graph_result(graph_result: dict[str, Any]) -> None:
    if int(graph_result["num_steps"]) < 2:
        raise ValueError("A graph result contains fewer than two steps")
    for field in (
        "clustering_coefficient",
        "local_contribution",
        "global_contribution",
        "score",
    ):
        finite_float(graph_result[field])
    path_length = graph_result.get("average_shortest_path_length")
    if path_length is not None:
        finite_float(path_length)
    graph = graph_result.get("graph") or {}
    sequence = graph.get("cluster_sequence") or []
    if len(sequence) != graph_result["num_steps"]:
        raise ValueError("Cluster sequence length does not match num_steps")


def read_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Result file does not exist: {path}")

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    signature: dict[str, Any] | None = None
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Malformed JSON at {path}:{line_number}") from error
            if record.get("experiment_id") != EXPERIMENT_ID:
                raise ValueError(f"Experiment mismatch at {path}:{line_number}")
            question_id = record.get("source", {}).get("question_id")
            if not question_id:
                raise ValueError(f"Missing question_id at {path}:{line_number}")
            if question_id in seen:
                raise ValueError(f"Duplicate question_id: {question_id}")
            seen.add(question_id)

            current_signature = record.get("run_signature")
            if signature is None:
                signature = current_signature
            elif current_signature != signature:
                raise ValueError(f"Run signature mismatch at {path}:{line_number}")

            pair = record.get("candidate_pair") or {}
            positive = pair.get("positive") or {}
            negative = pair.get("negative") or {}
            if positive.get("rating") != 1 or negative.get("rating") != -1:
                raise ValueError(f"Invalid candidate ratings at {path}:{line_number}")
            validate_graph_result(positive["graph_result"])
            validate_graph_result(negative["graph_result"])

            curve = record.get("chosen_trajectory_prefix_curve") or []
            chosen_count = int(record["chosen_trajectory"]["step_count"])
            expected_prefixes = list(range(2, chosen_count + 1))
            actual_prefixes = [int(point["prefix_step_count"]) for point in curve]
            if actual_prefixes != expected_prefixes:
                raise ValueError(f"Invalid prefix curve at {path}:{line_number}")
            for point in curve:
                validate_graph_result(point["graph_result"])
            records.append(record)
    if not records:
        raise ValueError(f"No result rows found in {path}")
    return records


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
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if count >= 2 else None
    median = float(np.median(values))
    display_std = "NA" if std is None else f"{std:.6f}"
    return {
        "sample_count": count,
        "sample_mean": mean,
        "sample_std": std,
        "sample_median": median,
        "mean_pm_std": f"{mean:.6f} \u00b1 {display_std}",
    }


def bootstrap_distribution(values: np.ndarray) -> dict[str, Any]:
    if values.size == 0:
        return {
            "bootstrap_mean": None,
            "bootstrap_se": None,
            "ci95": [None, None],
        }
    return {
        "bootstrap_mean": float(np.mean(values)),
        "bootstrap_se": float(np.std(values, ddof=1)),
        "ci95": [
            float(np.quantile(values, 0.025)),
            float(np.quantile(values, 0.975)),
        ],
    }


def candidate_arrays(
    records: list[dict[str, Any]], field: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positive = np.asarray(
        [
            finite_float(
                record["candidate_pair"]["positive"]["graph_result"][field]
            )
            for record in records
        ],
        dtype=np.float64,
    )
    negative = np.asarray(
        [
            finite_float(
                record["candidate_pair"]["negative"]["graph_result"][field]
            )
            for record in records
        ],
        dtype=np.float64,
    )
    return positive, negative, positive - negative


def bootstrap_candidate_metrics(
    arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, dict[str, dict[str, Any]]]:
    sample_count = next(iter(arrays.values()))[0].size
    estimates = {
        field: {
            key: np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
            for key in (
                "positive_mean",
                "negative_mean",
                "mean_difference",
                "strict_pairwise_accuracy",
                "tie_rate",
            )
        }
        for field in arrays
    }
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    batch_size = 100
    for start in range(0, BOOTSTRAP_SAMPLES, batch_size):
        stop = min(start + batch_size, BOOTSTRAP_SAMPLES)
        indices = rng.integers(
            0,
            sample_count,
            size=(stop - start, sample_count),
            dtype=np.int32,
        )
        for field, (positive, negative, differences) in arrays.items():
            sampled_positive = positive[indices]
            sampled_negative = negative[indices]
            sampled_differences = differences[indices]
            estimates[field]["positive_mean"][start:stop] = np.mean(
                sampled_positive, axis=1
            )
            estimates[field]["negative_mean"][start:stop] = np.mean(
                sampled_negative, axis=1
            )
            estimates[field]["mean_difference"][start:stop] = np.mean(
                sampled_differences, axis=1
            )
            estimates[field]["strict_pairwise_accuracy"][start:stop] = np.mean(
                sampled_differences > TIE_TOLERANCE, axis=1
            )
            estimates[field]["tie_rate"][start:stop] = np.mean(
                np.abs(sampled_differences) <= TIE_TOLERANCE, axis=1
            )
    return {
        field: {
            key: bootstrap_distribution(values)
            for key, values in field_estimates.items()
        }
        for field, field_estimates in estimates.items()
    }


def wilcoxon_summary(differences: np.ndarray) -> dict[str, Any]:
    if not np.any(np.abs(differences) > TIE_TOLERANCE):
        return {
            "statistic": 0.0,
            "two_sided_p_value": 1.0,
            "status": "all_ties",
        }
    result = wilcoxon(
        differences,
        zero_method="wilcox",
        correction=False,
        alternative="two-sided",
        method="auto",
    )
    return {
        "statistic": finite_float(result.statistic),
        "two_sided_p_value": finite_float(result.pvalue),
        "status": "ok",
    }


def candidate_field_summary(
    positive: np.ndarray,
    negative: np.ndarray,
    differences: np.ndarray,
    bootstrap: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    count = int(differences.size)
    positive_wins = int(np.sum(differences > TIE_TOLERANCE))
    negative_wins = int(np.sum(differences < -TIE_TOLERANCE))
    ties = int(np.sum(np.abs(differences) <= TIE_TOLERANCE))
    if positive_wins + negative_wins + ties != count:
        raise AssertionError("Pair outcomes do not sum to the pair count")

    difference_std = (
        float(np.std(differences, ddof=1)) if differences.size >= 2 else None
    )
    cohens_dz = (
        float(np.mean(differences) / difference_std)
        if difference_std is not None and difference_std > TIE_TOLERANCE
        else None
    )
    non_tied = positive_wins + negative_wins
    sign_p_value = (
        float(binomtest(positive_wins, non_tied, p=0.5).pvalue)
        if non_tied
        else 1.0
    )
    return {
        "positive": sample_distribution(positive),
        "negative": sample_distribution(negative),
        "difference": sample_distribution(differences),
        "ordering": {
            "positive_wins": positive_wins,
            "negative_wins": negative_wins,
            "ties": ties,
            "strict_pairwise_accuracy": positive_wins / count,
            "negative_win_rate": negative_wins / count,
            "tie_rate": ties / count,
            "cohens_dz": cohens_dz,
            "exact_sign_test": {
                "non_tied_pairs": non_tied,
                "two_sided_p_value": sign_p_value,
            },
            "paired_wilcoxon": wilcoxon_summary(differences),
        },
        "bootstrap": bootstrap,
    }


def summarize_candidate_pairs(records: list[dict[str, Any]]) -> dict[str, Any]:
    arrays = {field: candidate_arrays(records, field) for field in SCORE_FIELDS}
    bootstrap = bootstrap_candidate_metrics(arrays)
    fields = {
        field: candidate_field_summary(*arrays[field], bootstrap[field])
        for field in SCORE_FIELDS
    }
    for metrics in fields.values():
        ordering = metrics["ordering"]
        if (
            ordering["positive_wins"]
            + ordering["negative_wins"]
            + ordering["ties"]
            != len(records)
        ):
            raise AssertionError("Pair outcome invariant failed")
    return {
        "pair_count": len(records),
        "tie_tolerance": TIE_TOLERANCE,
        "score_metrics": fields,
    }


def bootstrap_prefix_metrics(
    arrays: dict[str, tuple[np.ndarray, np.ndarray]], seed: int
) -> dict[str, dict[str, dict[str, Any]]]:
    sample_count = next(iter(arrays.values()))[0].size
    estimates = {
        field: {
            key: np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
            for key in (
                "current_mean",
                "mean_difference_from_previous",
                "mean_absolute_difference",
                "change_rate",
            )
        }
        for field in arrays
    }
    rng = np.random.default_rng(seed)
    batch_size = 100
    for start in range(0, BOOTSTRAP_SAMPLES, batch_size):
        stop = min(start + batch_size, BOOTSTRAP_SAMPLES)
        indices = rng.integers(
            0,
            sample_count,
            size=(stop - start, sample_count),
            dtype=np.int32,
        )
        for field, (current, differences) in arrays.items():
            sampled_current = current[indices]
            sampled_differences = differences[indices]
            estimates[field]["current_mean"][start:stop] = np.mean(
                sampled_current, axis=1
            )
            estimates[field]["mean_difference_from_previous"][start:stop] = (
                np.mean(sampled_differences, axis=1)
            )
            estimates[field]["mean_absolute_difference"][start:stop] = np.mean(
                np.abs(sampled_differences), axis=1
            )
            estimates[field]["change_rate"][start:stop] = np.mean(
                np.abs(sampled_differences) > TIE_TOLERANCE, axis=1
            )
    return {
        field: {
            key: bootstrap_distribution(values)
            for key, values in field_estimates.items()
        }
        for field, field_estimates in estimates.items()
    }


def prefix_length_summary(
    prefix_step_count: int,
    points: list[tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for field in SCORE_FIELDS:
        current = np.asarray(
            [finite_float(current_point[field]) for _, current_point in points],
            dtype=np.float64,
        )
        previous = np.asarray(
            [finite_float(previous_point[field]) for previous_point, _ in points],
            dtype=np.float64,
        )
        arrays[field] = (current, current - previous)
    bootstrap = bootstrap_prefix_metrics(
        arrays, BOOTSTRAP_SEED + prefix_step_count
    )

    field_summaries: dict[str, Any] = {}
    for field, (current, differences) in arrays.items():
        change_count = int(np.sum(np.abs(differences) > TIE_TOLERANCE))
        field_summaries[field] = {
            "current": sample_distribution(current),
            "difference_from_previous": sample_distribution(differences),
            "absolute_difference": sample_distribution(np.abs(differences)),
            "change_count": change_count,
            "change_rate": change_count / len(points),
            "bootstrap": bootstrap[field],
        }

    previous_assigned = sorted(
        {int(previous["assigned_cluster_count"]) for previous, _ in points}
    )
    current_assigned = sorted(
        {int(current["assigned_cluster_count"]) for _, current in points}
    )
    previous_configured = sorted(
        {int(previous["configured_cluster_count"]) for previous, _ in points}
    )
    current_configured = sorted(
        {int(current["configured_cluster_count"]) for _, current in points}
    )
    if len(previous_configured) != 1 or len(current_configured) != 1:
        raise AssertionError("Configured cluster count must be fixed at each prefix length")
    cluster_count_changed = previous_configured[0] != current_configured[0]
    if cluster_count_changed != (prefix_step_count in CLUSTER_CHANGE_POINTS):
        raise AssertionError("Unexpected configured cluster-count change point")
    return {
        "prefix_step_count": prefix_step_count,
        "question_count": len(points),
        "cluster_schedule": {
            "previous_assigned_cluster_counts": previous_assigned,
            "assigned_cluster_counts": current_assigned,
            "previous_configured_cluster_count": previous_configured[0],
            "configured_cluster_count": current_configured[0],
            "cluster_count_changed": cluster_count_changed,
            "marked_hyperparameter_change_point": (
                prefix_step_count in CLUSTER_CHANGE_POINTS
            ),
        },
        "score_metrics": field_summaries,
    }


def summarize_prefix_curves(records: list[dict[str, Any]]) -> dict[str, Any]:
    trajectory_lengths = np.asarray(
        [int(record["chosen_trajectory"]["step_count"]) for record in records],
        dtype=np.float64,
    )
    point_count = sum(
        len(record["chosen_trajectory_prefix_curve"]) for record in records
    )
    multi_point_curves = [
        record
        for record in records
        if len(record["chosen_trajectory_prefix_curve"]) >= 2
    ]
    constant_count = 0
    for record in multi_point_curves:
        scores = np.asarray(
            [
                finite_float(point["graph_result"]["score"])
                for point in record["chosen_trajectory_prefix_curve"]
            ],
            dtype=np.float64,
        )
        if float(np.max(scores) - np.min(scores)) <= TIE_TOLERANCE:
            constant_count += 1

    by_length: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(
        list
    )
    for record in records:
        curve = record["chosen_trajectory_prefix_curve"]
        by_prefix = {
            int(point["prefix_step_count"]): point["graph_result"]
            for point in curve
        }
        for prefix_step_count in range(3, max(by_prefix) + 1):
            by_length[prefix_step_count].append(
                (by_prefix[prefix_step_count - 1], by_prefix[prefix_step_count])
            )

    length_summaries = [
        prefix_length_summary(prefix_step_count, by_length[prefix_step_count])
        for prefix_step_count in sorted(by_length)
    ]
    if point_count != sum(
        len(record["chosen_trajectory_prefix_curve"]) for record in records
    ):
        raise AssertionError("Prefix point count invariant failed")
    return {
        "curve_count": len(records),
        "point_count": point_count,
        "trajectory_step_count": sample_distribution(trajectory_lengths),
        "curves_with_at_least_two_points": len(multi_point_curves),
        "constant_score_curves": {
            "count": constant_count,
            "denominator": len(multi_point_curves),
            "rate": (
                constant_count / len(multi_point_curves)
                if multi_point_curves
                else None
            ),
        },
        "cluster_change_points": list(CLUSTER_CHANGE_POINTS),
        "by_prefix_step_count": length_summaries,
    }


def count_source_values(
    records: list[dict[str, Any]], field: str
) -> dict[str, int]:
    return dict(
        sorted(Counter(str(record["source"].get(field)) for record in records).items())
    )


def source_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    raw_step_counts = Counter(
        int(record["candidate_pair"]["raw_step_index"]) for record in records
    )
    return {
        "question_count": len(records),
        "generation_counts": count_source_values(records, "generation"),
        "finish_reason_counts": count_source_values(records, "finish_reason"),
        "candidate_raw_step_index_counts": {
            str(key): value for key, value in sorted(raw_step_counts.items())
        },
    }


def main() -> None:
    records = read_results(RESULT_PATH)
    summary = {
        "summary_schema_version": "1.0",
        "experiment_id": EXPERIMENT_ID,
        "source_file": "experiment_outputs/exp_sarl_prm800k/results.jsonl",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "definitions": {
            "pairing_unit": "same question, same chosen prefix, opposite candidate rating",
            "strict_pairwise_accuracy": (
                "fraction of all pairs with positive score greater than negative "
                f"score by more than {TIE_TOLERANCE}"
            ),
            "tie": f"absolute paired difference at most {TIE_TOLERANCE}",
            "prefix_curve": (
                "the chosen trajectory is reclustered and rescored independently "
                "at every length from two steps onward"
            ),
            "constant_curve_denominator": (
                "curves with at least two score points, equivalent to trajectories "
                "with at least three chosen steps"
            ),
        },
        "bootstrap": {
            "unit": "complete_unique_question",
            "samples": BOOTSTRAP_SAMPLES,
            "base_seed": BOOTSTRAP_SEED,
            "interval": "percentile_95",
            "bootstrap_se_definition": (
                "sample standard deviation of the bootstrap estimates"
            ),
        },
        "source_coverage": source_summary(records),
        "candidate_pairs": summarize_candidate_pairs(records),
        "prefix_curves": summarize_prefix_curves(records),
    }
    if "auc" in json.dumps(summary, ensure_ascii=False).lower():
        raise AssertionError("The summary must not contain pooled AUC metrics")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Analyzed {len(records):,} unique questions from {RESULT_PATH}")
    print(f"Wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
