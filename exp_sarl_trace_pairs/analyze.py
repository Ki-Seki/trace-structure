"""Analyze one SARL Trace Pairs result file without rerunning the scorer."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.stats import binomtest


SUPPORTED_SUBSETS = (
    "openr1-math",
    "acemath-mixed",
    "opencode-reasoning2",
    "general-agentbench",
)
BOOTSTRAP_SAMPLES = 5_000
BOOTSTRAP_SEED = 42
OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "experiment_outputs"
    / "exp_sarl_trace_pairs"
)
SCORE_FIELDS = (
    "score",
    "local_contribution",
    "global_contribution",
)
DIAGNOSTIC_FIELDS = (
    "num_steps",
    "reasoning_chars",
    "num_assigned_clusters",
    "num_graph_nodes",
    "num_edges",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze one SARL Trace Pairs result config."
    )
    parser.add_argument("--subset", required=True, choices=SUPPORTED_SUBSETS)
    return parser.parse_args()


def read_results(path: Path, subset: str) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Result file does not exist: {path}")

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Malformed JSON at {path}:{line_number}") from error
            if record.get("dataset", {}).get("config") != subset:
                raise ValueError(f"Config mismatch at {path}:{line_number}")
            group_id = record.get("dataset", {}).get("group_id")
            if not group_id:
                raise ValueError(f"Missing group_id at {path}:{line_number}")
            if group_id in seen:
                raise ValueError(f"Duplicate group_id: {group_id}")
            seen.add(group_id)
            records.append(record)
    if not records:
        raise ValueError(f"No result rows found in {path}")
    return records


def finite_float(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite numeric value: {value}")
    return number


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


def paired_arrays(
    records: list[dict[str, Any]], field: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positive = np.asarray(
        [finite_float(record["positive"][field]) for record in records],
        dtype=np.float64,
    )
    negative = np.asarray(
        [finite_float(record["negative"][field]) for record in records],
        dtype=np.float64,
    )
    return positive, negative, positive - negative


def bootstrap_paired_fields(
    arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    seed: int,
) -> dict[str, dict[str, dict[str, Any]]]:
    if not arrays:
        return {}
    sample_count = next(iter(arrays.values()))[0].size
    if sample_count == 0:
        return {
            field: {
                key: bootstrap_distribution(np.asarray([], dtype=np.float64))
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

    estimates: dict[str, dict[str, np.ndarray]] = {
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
        for field, (positive, negative, differences) in arrays.items():
            estimates[field]["positive_mean"][start:stop] = np.mean(
                positive[indices], axis=1
            )
            estimates[field]["negative_mean"][start:stop] = np.mean(
                negative[indices], axis=1
            )
            estimates[field]["mean_difference"][start:stop] = np.mean(
                differences[indices], axis=1
            )
            estimates[field]["strict_pairwise_accuracy"][start:stop] = np.mean(
                differences[indices] > 0.0, axis=1
            )
            estimates[field]["tie_rate"][start:stop] = np.mean(
                differences[indices] == 0.0, axis=1
            )
    return {
        field: {
            key: bootstrap_distribution(values)
            for key, values in field_estimates.items()
        }
        for field, field_estimates in estimates.items()
    }


def score_field_summary(
    positive: np.ndarray,
    negative: np.ndarray,
    differences: np.ndarray,
    bootstrap: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    count = int(differences.size)
    positive_wins = int(np.sum(differences > 0.0))
    negative_wins = int(np.sum(differences < 0.0))
    ties = int(np.sum(differences == 0.0))
    if positive_wins + negative_wins + ties != count:
        raise AssertionError("Pair outcome counts do not sum to the cohort size")

    delta_std = float(np.std(differences, ddof=1)) if count >= 2 else None
    if delta_std is None or delta_std == 0.0:
        cohens_dz = None
    else:
        cohens_dz = float(np.mean(differences) / delta_std)
    non_ties = positive_wins + negative_wins
    sign_p_value = (
        float(binomtest(positive_wins, non_ties, p=0.5).pvalue)
        if non_ties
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
            "strict_pairwise_accuracy": positive_wins / count if count else None,
            "negative_win_rate": negative_wins / count if count else None,
            "tie_rate": ties / count if count else None,
            "cohens_dz": cohens_dz,
            "exact_sign_test": {
                "non_tied_pairs": non_ties,
                "two_sided_p_value": sign_p_value,
            },
        },
        "bootstrap": bootstrap,
    }


def paired_descriptive_summary(
    records: list[dict[str, Any]], field: str
) -> dict[str, Any]:
    positive, negative, differences = paired_arrays(records, field)
    return {
        "positive": sample_distribution(positive),
        "negative": sample_distribution(negative),
        "difference": sample_distribution(differences),
    }


def count_values(
    records: list[dict[str, Any]], side: str, field: str
) -> dict[str, int]:
    return dict(
        sorted(Counter(str(record[side][field]) for record in records).items())
    )


def rate_summary(
    records: list[dict[str, Any]], predicate: Callable[[dict[str, Any]], bool]
) -> dict[str, Any]:
    count = sum(bool(predicate(record)) for record in records)
    return {
        "count": count,
        "rate": count / len(records) if records else None,
    }


def coverage_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "positive": {
            "extraction_modes": count_values(records, "positive", "extraction_mode"),
            "statuses": count_values(records, "positive", "status"),
            "zero_score": rate_summary(
                records, lambda record: record["positive"]["score"] == 0.0
            ),
            "connected_graph": rate_summary(
                records, lambda record: record["positive"]["graph_connected"]
            ),
        },
        "negative": {
            "extraction_modes": count_values(records, "negative", "extraction_mode"),
            "statuses": count_values(records, "negative", "status"),
            "zero_score": rate_summary(
                records, lambda record: record["negative"]["score"] == 0.0
            ),
            "connected_graph": rate_summary(
                records, lambda record: record["negative"]["graph_connected"]
            ),
        },
    }


def summarize_cohort(
    records: list[dict[str, Any]], bootstrap_seed: int
) -> dict[str, Any]:
    arrays = {field: paired_arrays(records, field) for field in SCORE_FIELDS}
    bootstraps = bootstrap_paired_fields(arrays, bootstrap_seed)
    score_summaries = {
        field: score_field_summary(*arrays[field], bootstraps[field])
        for field in SCORE_FIELDS
    }
    diagnostics = {
        field: paired_descriptive_summary(records, field)
        for field in DIAGNOSTIC_FIELDS
    }
    return {
        "pair_count": len(records),
        "score_metrics": score_summaries,
        "trace_and_graph_diagnostics": diagnostics,
        "coverage": coverage_summary(records),
    }


def is_valid_pair(record: dict[str, Any]) -> bool:
    return (
        record["positive"]["num_steps"] >= 2
        and record["negative"]["num_steps"] >= 2
    )


def summarize_partition(
    records: list[dict[str, Any]], seed_offset: int
) -> dict[str, Any]:
    valid = [record for record in records if is_valid_pair(record)]
    return {
        "all_pairs": summarize_cohort(records, BOOTSTRAP_SEED + seed_offset),
        "valid_pairs": summarize_cohort(
            valid, BOOTSTRAP_SEED + seed_offset + 1
        ),
    }


def main() -> None:
    args = parse_args()
    result_path = OUTPUT_DIR / f"results_{args.subset}.jsonl"
    summary_path = OUTPUT_DIR / f"summary_{args.subset}.json"
    records = read_results(result_path, args.subset)

    by_source_subset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_source_subset[record["dataset"]["source_subset"]].append(record)

    source_summaries = {
        source_subset: summarize_partition(subset_records, index * 2 + 10)
        for index, (source_subset, subset_records) in enumerate(
            sorted(by_source_subset.items())
        )
    }
    summary = {
        "summary_schema_version": "1.0",
        "experiment_id": "sarl_trace_pairs",
        "dataset_config": args.subset,
        "source_file": str(result_path.relative_to(result_path.parents[2])),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "bootstrap": {
            "unit": "complete_group",
            "samples": BOOTSTRAP_SAMPLES,
            "base_seed": BOOTSTRAP_SEED,
            "interval": "percentile_95",
            "bootstrap_se_definition": "sample standard deviation of bootstrap estimates",
        },
        "overall": summarize_partition(records, 0),
        "by_source_subset": source_summaries,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Analyzed {len(records):,} groups from {result_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
