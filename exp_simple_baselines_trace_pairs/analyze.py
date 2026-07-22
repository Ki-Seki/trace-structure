"""Analyze fixed simple grouped OOF pair predictions."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest


EXPERIMENT_ID = "simple_baselines_trace_pairs"
SUMMARY_SCHEMA_VERSION = "1.1"
SUPPORTED_SUBSETS = (
    "openr1-math",
    "acemath-mixed",
    "opencode-reasoning2",
    "general-agentbench",
)
READER_FEATURES = {
    "length-only": ("reasoning_token_count",),
    "length4": (
        "reasoning_chars",
        "reasoning_words",
        "step_count",
        "avg_step_chars",
    ),
    "format5": (
        "final_cue_position",
        "boxed_position",
        "word_entropy",
        "unique_word_ratio",
        "trigram_repeat_ratio",
    ),
}
BOOTSTRAP_SAMPLES = 5_000
BOOTSTRAP_SEED = 42
TIE_TOLERANCE = 1e-12
OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "experiment_outputs"
    / "exp_simple_baselines_trace_pairs"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze one simple-baseline config.")
    parser.add_argument("--subset", required=True, choices=SUPPORTED_SUBSETS)
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be positive")
    return args


def finite_float(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite numeric value: {value}")
    return number


def read_results(
    path: Path, subset: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not path.exists():
        raise FileNotFoundError(f"Result file does not exist: {path}")
    with path.open(encoding="utf-8") as handle:
        first = handle.readline()
        if not first:
            raise ValueError(f"Empty result file: {path}")
        metadata = json.loads(first)
        if metadata.get("record_type") != "run_metadata":
            raise ValueError("The first row must contain run metadata")
        records = [json.loads(line) for line in handle if line.strip()]
    if metadata.get("experiment_id") != EXPERIMENT_ID:
        raise ValueError("Experiment ID mismatch")
    if metadata["dataset"]["config"] != subset:
        raise ValueError("Dataset config mismatch")
    if set(metadata["readers"]) != set(READER_FEATURES):
        raise ValueError("Reader definition mismatch")
    seen_groups: set[str] = set()
    problem_folds: dict[str, int] = {}
    for record in records:
        if record.get("record_type") != "pair_prediction":
            raise ValueError("Unexpected result row type")
        group_id = record["group_id"]
        if group_id in seen_groups:
            raise ValueError(f"Duplicate group_id: {group_id}")
        seen_groups.add(group_id)
        problem_id = record["problem_id"]
        fold = int(record["fold"])
        previous = problem_folds.setdefault(problem_id, fold)
        if previous != fold:
            raise AssertionError("One problem_id appears in multiple folds")
        for side in ("positive", "negative"):
            if set(record[side]["features"]) != set(READER_FEATURES):
                raise ValueError(f"Reader features mismatch for {group_id} {side}")
            if set(record[side]["oof_scores"]) != set(READER_FEATURES):
                raise ValueError(f"OOF score mismatch for {group_id} {side}")
            for reader, features in READER_FEATURES.items():
                if set(record[side]["features"][reader]) != set(features):
                    raise ValueError(
                        f"Feature mismatch for {group_id} {side} {reader}"
                    )
                finite_float(record[side]["oof_scores"][reader])
    if len(records) != metadata["dataset"]["selected_group_count"]:
        raise AssertionError("Selected group count does not match result rows")
    return metadata, records


def sample_summary(values: np.ndarray) -> dict[str, Any]:
    count = int(len(values))
    mean = float(values.mean()) if count else None
    standard_deviation = float(values.std(ddof=1)) if count >= 2 else None
    return {
        "sample_count": count,
        "sample_mean": mean,
        "sample_std": standard_deviation,
        "mean_pm_std": (
            f"{mean:.6f} +/- {standard_deviation:.6f}"
            if standard_deviation is not None
            else (f"{mean:.6f} +/- null" if mean is not None else None)
        ),
    }


def summarize_bootstrap(values: np.ndarray) -> dict[str, Any]:
    return {
        "bootstrap_mean": float(values.mean()),
        "bootstrap_std": float(values.std(ddof=1)) if len(values) >= 2 else 0.0,
        "ci95": [
            float(np.quantile(values, 0.025)),
            float(np.quantile(values, 0.975)),
        ],
    }


def bootstrap_metrics(
    records: list[dict[str, Any]],
    differences: np.ndarray,
    positive: np.ndarray,
    negative: np.ndarray,
    sample_count: int,
    seed: int,
) -> dict[str, Any]:
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped_indices[record["problem_id"]].append(index)
    problems = list(grouped_indices)
    rows = []
    for problem in problems:
        indices = grouped_indices[problem]
        problem_differences = differences[indices]
        rows.append(
            (
                len(indices),
                float(positive[indices].sum()),
                float(negative[indices].sum()),
                float(problem_differences.sum()),
                int(np.sum(problem_differences > TIE_TOLERANCE)),
                int(np.sum(np.abs(problem_differences) <= TIE_TOLERANCE)),
            )
        )
    matrix = np.asarray(rows, dtype=np.float64)
    estimates = {
        name: np.empty(sample_count, dtype=np.float64)
        for name in (
            "positive_mean",
            "negative_mean",
            "mean_difference",
            "strict_pairwise_accuracy",
            "tie_rate",
        )
    }
    rng = np.random.default_rng(seed)
    chunk_size = 250
    for start in range(0, sample_count, chunk_size):
        stop = min(start + chunk_size, sample_count)
        sampled = rng.integers(0, len(problems), size=(stop - start, len(problems)))
        counts = matrix[sampled, 0].sum(axis=1)
        estimates["positive_mean"][start:stop] = matrix[sampled, 1].sum(axis=1) / counts
        estimates["negative_mean"][start:stop] = matrix[sampled, 2].sum(axis=1) / counts
        estimates["mean_difference"][start:stop] = matrix[sampled, 3].sum(axis=1) / counts
        estimates["strict_pairwise_accuracy"][start:stop] = (
            matrix[sampled, 4].sum(axis=1) / counts
        )
        estimates["tie_rate"][start:stop] = matrix[sampled, 5].sum(axis=1) / counts
    return {name: summarize_bootstrap(values) for name, values in estimates.items()}


def reader_metrics(
    records: list[dict[str, Any]],
    reader: str,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    positive = np.asarray(
        [finite_float(record["positive"]["oof_scores"][reader]) for record in records],
        dtype=np.float64,
    )
    negative = np.asarray(
        [finite_float(record["negative"]["oof_scores"][reader]) for record in records],
        dtype=np.float64,
    )
    differences = positive - negative
    positive_wins = int(np.sum(differences > TIE_TOLERANCE))
    negative_wins = int(np.sum(differences < -TIE_TOLERANCE))
    ties = int(len(differences) - positive_wins - negative_wins)
    non_tied = positive_wins + negative_wins
    difference_std = float(differences.std(ddof=1)) if len(differences) >= 2 else None
    cohens_dz = (
        float(differences.mean() / difference_std)
        if difference_std is not None and difference_std > 0
        else None
    )
    return {
        "positive_scores": sample_summary(positive),
        "negative_scores": sample_summary(negative),
        "paired_difference": sample_summary(differences),
        "ordering": {
            "positive_wins": positive_wins,
            "negative_wins": negative_wins,
            "ties": ties,
            "strict_pairwise_accuracy": float(positive_wins / len(differences)),
            "negative_win_rate": float(negative_wins / len(differences)),
            "tie_rate": float(ties / len(differences)),
            "cohens_dz": cohens_dz,
            "exact_sign_test": {
                "non_tied_pairs": non_tied,
                "two_sided_p_value": (
                    float(binomtest(positive_wins, non_tied, 0.5).pvalue)
                    if non_tied
                    else None
                ),
            },
        },
        "bootstrap": bootstrap_metrics(
            records,
            differences,
            positive,
            negative,
            bootstrap_samples,
            seed,
        ),
    }


def cohort_summary(
    records: list[dict[str, Any]], bootstrap_samples: int, seed: int
) -> dict[str, Any]:
    return {
        "pair_count": len(records),
        "readers": {
            reader: reader_metrics(
                records,
                reader,
                bootstrap_samples,
                seed + index,
            )
            for index, reader in enumerate(READER_FEATURES)
        },
    }


def feature_diagnostics(records: list[dict[str, Any]]) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {}
    for reader, features in READER_FEATURES.items():
        diagnostics[reader] = {}
        for feature in features:
            positive = np.asarray(
                [record["positive"]["features"][reader][feature] for record in records],
                dtype=np.float64,
            )
            negative = np.asarray(
                [record["negative"]["features"][reader][feature] for record in records],
                dtype=np.float64,
            )
            differences = positive - negative
            diagnostics[reader][feature] = {
                "positive": sample_summary(positive),
                "negative": sample_summary(negative),
                "paired_difference": sample_summary(differences),
                "positive_greater_rate": float(np.mean(differences > TIE_TOLERANCE)),
                "negative_greater_rate": float(
                    np.mean(differences < -TIE_TOLERANCE)
                ),
                "tie_rate": float(np.mean(np.abs(differences) <= TIE_TOLERANCE)),
            }
    return diagnostics


def write_summary(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    result_path = OUTPUT_DIR / f"results_{args.subset}.jsonl"
    summary_path = OUTPUT_DIR / f"summary_{args.subset}.json"
    metadata, records = read_results(result_path, args.subset)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["source_subset"]].append(record)
    by_source_subset = {
        source_subset: cohort_summary(
            grouped[source_subset],
            args.bootstrap_samples,
            BOOTSTRAP_SEED + 100 * (index + 1),
        )
        for index, source_subset in enumerate(sorted(grouped))
    }
    summary = {
        "summary_schema_version": SUMMARY_SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "dataset_config": args.subset,
        "source_file": result_path.name,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "readers": {key: list(value) for key, value in READER_FEATURES.items()},
            "model": "StandardScaler plus ordinary least squares",
            "evaluation": "strict same-group positive-versus-negative ordering",
            "cv": metadata["cv"],
        },
        "bootstrap": {
            "unit": "complete problem_id group",
            "samples": args.bootstrap_samples,
            "base_seed": BOOTSTRAP_SEED,
            "reported_dispersion": "bootstrap standard deviation",
            "interval": "percentile 95% CI",
        },
        "overall": cohort_summary(
            records,
            args.bootstrap_samples,
            BOOTSTRAP_SEED,
        ),
        "by_source_subset": by_source_subset,
        "feature_diagnostics": feature_diagnostics(records),
    }
    write_summary(summary_path, summary)
    parts = []
    for reader, metrics in summary["overall"]["readers"].items():
        pairacc = metrics["ordering"]["strict_pairwise_accuracy"]
        standard_deviation = metrics["bootstrap"]["strict_pairwise_accuracy"][
            "bootstrap_std"
        ]
        parts.append(f"{reader}={pairacc:.4f} +/- {standard_deviation:.4f}")
    print(f"{args.subset}: {len(records):,} pairs; " + ", ".join(parts))
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
