"""Analyze one TDA Trace Pairs result file without retraining readers."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, pearsonr, spearmanr, wilcoxon


SUPPORTED_SUBSETS = (
    "openr1-math",
    "acemath-mixed",
    "opencode-reasoning2",
    "general-agentbench",
)
READERS = (
    "length4",
    "format5",
    "tda28",
    "tda28_plus_format5",
)
BOOTSTRAP_SAMPLES = 5_000
BOOTSTRAP_SEED = 42
TIE_TOLERANCE = 1e-12
OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "experiment_outputs"
    / "exp_tda_trace_pairs"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze one TDA result config.")
    parser.add_argument("--subset", required=True, choices=SUPPORTED_SUBSETS)
    return parser.parse_args()


def finite_float(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite numeric value: {value}")
    return number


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
            if not group_id or group_id in seen:
                raise ValueError(f"Missing or duplicate group_id at {path}:{line_number}")
            seen.add(group_id)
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
    mean = float(values.mean())
    standard_deviation = float(values.std(ddof=1)) if count >= 2 else None
    return {
        "sample_count": count,
        "sample_mean": mean,
        "sample_std": standard_deviation,
        "sample_median": float(np.median(values)),
        "mean_pm_std": (
            f"{mean:.6f} +/- {standard_deviation:.6f}"
            if standard_deviation is not None
            else f"{mean:.6f} +/- NA"
        ),
    }


def bootstrap_distribution(values: np.ndarray) -> dict[str, Any]:
    if values.size == 0:
        return {"bootstrap_mean": None, "bootstrap_se": None, "ci95": [None, None]}
    return {
        "bootstrap_mean": float(values.mean()),
        "bootstrap_se": float(values.std(ddof=1)) if values.size >= 2 else 0.0,
        "ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
    }


def reader_arrays(
    records: list[dict[str, Any]], reader: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positive = np.asarray(
        [finite_float(record["readers"][reader]["positive_score"]) for record in records],
        dtype=np.float64,
    )
    negative = np.asarray(
        [finite_float(record["readers"][reader]["negative_score"]) for record in records],
        dtype=np.float64,
    )
    return positive, negative, positive - negative


def bootstrap_readers(
    records: list[dict[str, Any]],
    arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    seed: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    if not records:
        return {}, {}
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped_indices[record["dataset"]["problem_id"]].append(index)
    problems = list(grouped_indices)
    estimates = {
        reader: {
            key: np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
            for key in (
                "positive_mean",
                "negative_mean",
                "mean_difference",
                "strict_pairwise_accuracy",
                "tie_rate",
            )
        }
        for reader in READERS
    }
    problem_values: dict[str, dict[str, np.ndarray]] = {}
    for reader, (positive, negative, differences) in arrays.items():
        rows = []
        for problem in problems:
            indices = grouped_indices[problem]
            values = differences[indices]
            rows.append(
                (
                    len(indices),
                    float(positive[indices].sum()),
                    float(negative[indices].sum()),
                    float(values.sum()),
                    int(np.sum(values > TIE_TOLERANCE)),
                    int(np.sum(np.abs(values) <= TIE_TOLERANCE)),
                )
            )
        matrix = np.asarray(rows, dtype=np.float64)
        problem_values[reader] = {
            "count": matrix[:, 0],
            "positive_sum": matrix[:, 1],
            "negative_sum": matrix[:, 2],
            "difference_sum": matrix[:, 3],
            "wins": matrix[:, 4],
            "ties": matrix[:, 5],
        }
    rng = np.random.default_rng(seed)
    batch_size = 100
    for start in range(0, BOOTSTRAP_SAMPLES, batch_size):
        stop = min(start + batch_size, BOOTSTRAP_SAMPLES)
        sampled = rng.integers(
            0,
            len(problems),
            size=(stop - start, len(problems)),
            dtype=np.int32,
        )
        for reader, values in problem_values.items():
            counts = values["count"][sampled].sum(axis=1)
            estimates[reader]["positive_mean"][start:stop] = (
                values["positive_sum"][sampled].sum(axis=1) / counts
            )
            estimates[reader]["negative_mean"][start:stop] = (
                values["negative_sum"][sampled].sum(axis=1) / counts
            )
            estimates[reader]["mean_difference"][start:stop] = (
                values["difference_sum"][sampled].sum(axis=1) / counts
            )
            estimates[reader]["strict_pairwise_accuracy"][start:stop] = (
                values["wins"][sampled].sum(axis=1) / counts
            )
            estimates[reader]["tie_rate"][start:stop] = (
                values["ties"][sampled].sum(axis=1) / counts
            )
    summaries = {
        reader: {
            key: bootstrap_distribution(values)
            for key, values in reader_estimates.items()
        }
        for reader, reader_estimates in estimates.items()
    }
    strict_estimates = {
        reader: reader_estimates["strict_pairwise_accuracy"]
        for reader, reader_estimates in estimates.items()
    }
    return summaries, strict_estimates


def reader_summary(
    positive: np.ndarray,
    negative: np.ndarray,
    differences: np.ndarray,
    bootstrap: dict[str, Any],
) -> dict[str, Any]:
    positive_wins = int(np.sum(differences > TIE_TOLERANCE))
    negative_wins = int(np.sum(differences < -TIE_TOLERANCE))
    ties = int(np.sum(np.abs(differences) <= TIE_TOLERANCE))
    if positive_wins + negative_wins + ties != len(differences):
        raise AssertionError("Pair outcomes do not sum to the valid cohort")
    standard_deviation = (
        float(differences.std(ddof=1)) if len(differences) >= 2 else None
    )
    cohens_dz = (
        float(differences.mean() / standard_deviation)
        if standard_deviation not in (None, 0.0)
        else None
    )
    non_ties = positive_wins + negative_wins
    sign_p_value = (
        float(binomtest(positive_wins, non_ties, p=0.5).pvalue)
        if non_ties
        else 1.0
    )
    nonzero = differences[np.abs(differences) > TIE_TOLERANCE]
    if nonzero.size:
        wilcoxon_result = wilcoxon(nonzero, alternative="two-sided")
        wilcoxon_summary = {
            "nonzero_pairs": int(nonzero.size),
            "statistic": float(wilcoxon_result.statistic),
            "two_sided_p_value": float(wilcoxon_result.pvalue),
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
                "two_sided_p_value": sign_p_value,
            },
            "paired_wilcoxon": wilcoxon_summary,
        },
        "bootstrap": bootstrap,
    }


def paired_diagnostic(
    records: list[dict[str, Any]], getter: Any
) -> dict[str, Any]:
    positive = np.asarray([finite_float(getter(record["positive"])) for record in records])
    negative = np.asarray([finite_float(getter(record["negative"])) for record in records])
    return {
        "positive": sample_distribution(positive),
        "negative": sample_distribution(negative),
        "difference": sample_distribution(positive - negative),
    }


def safe_correlation(x: np.ndarray, y: np.ndarray, method: str) -> float | None:
    if len(x) < 3 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return None
    result = pearsonr(x, y) if method == "pearson" else spearmanr(x, y)
    value = float(result.statistic)
    return value if math.isfinite(value) else None


def feature_step_correlations(records: list[dict[str, Any]]) -> dict[str, Any]:
    traces = [record[side] for record in records for side in ("positive", "negative")]
    if not traces:
        return {}
    names = list(traces[0]["tda28"])
    steps = np.asarray([trace["length4"]["step_count"] for trace in traces], dtype=float)
    output: dict[str, Any] = {}
    for name in names:
        values = np.asarray([trace["tda28"][name] for trace in traces], dtype=float)
        output[name] = {
            "pearson": safe_correlation(values, steps, "pearson"),
            "spearman": safe_correlation(values, steps, "spearman"),
        }
    return output


def summarize_partition(records: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    valid = [record for record in records if record["cv"]["eligible"]]
    invalid = [record for record in records if not record["cv"]["eligible"]]
    invalid_reasons = Counter(
        reason for record in invalid for reason in record["cv"]["exclusion_reasons"]
    )
    extraction_modes = {
        side: dict(sorted(Counter(record[side]["extraction_mode"] for record in records).items()))
        for side in ("positive", "negative")
    }
    result: dict[str, Any] = {
        "selected_pair_count": len(records),
        "valid_pair_count": len(valid),
        "invalid_pair_count": len(invalid),
        "invalid_reasons": dict(sorted(invalid_reasons.items())),
        "extraction_modes": extraction_modes,
    }
    if not valid:
        result.update(
            {
                "reader_metrics": {},
                "incremental_validity": None,
                "trace_diagnostics": {},
                "tda_step_correlations": {},
            }
        )
        return result
    arrays = {reader: reader_arrays(valid, reader) for reader in READERS}
    bootstraps, strict_estimates = bootstrap_readers(valid, arrays, seed)
    reader_metrics = {
        reader: reader_summary(*arrays[reader], bootstraps[reader])
        for reader in READERS
    }
    delta = (
        strict_estimates["tda28_plus_format5"] - strict_estimates["format5"]
    )
    point_delta = (
        reader_metrics["tda28_plus_format5"]["ordering"]["strict_pairwise_accuracy"]
        - reader_metrics["format5"]["ordering"]["strict_pairwise_accuracy"]
    )
    diagnostics = {
        "step_count": paired_diagnostic(valid, lambda trace: trace["length4"]["step_count"]),
        "reasoning_chars": paired_diagnostic(
            valid, lambda trace: trace["length4"]["reasoning_chars"]
        ),
        "h0_total_interval_count": paired_diagnostic(
            valid, lambda trace: trace["tda_diagnostics"]["h0_total_interval_count"]
        ),
        "h0_finite_death_count": paired_diagnostic(
            valid, lambda trace: trace["tda_diagnostics"]["h0_finite_death_count"]
        ),
        "h1_total_interval_count": paired_diagnostic(
            valid, lambda trace: trace["tda_diagnostics"]["h1_total_interval_count"]
        ),
    }
    result.update(
        {
            "reader_metrics": reader_metrics,
            "incremental_validity": {
                "comparison": "tda28_plus_format5_minus_format5",
                "strict_pairwise_accuracy_difference": point_delta,
                "bootstrap": bootstrap_distribution(delta),
            },
            "trace_diagnostics": diagnostics,
            "tda_step_correlations": feature_step_correlations(valid),
        }
    )
    return result


def assert_forbidden_keys(value: Any) -> None:
    forbidden_fragments = ("a" + "uc", "r" + "oc")
    if isinstance(value, dict):
        for key, nested in value.items():
            lowered = str(key).lower()
            if any(fragment in lowered for fragment in forbidden_fragments):
                raise AssertionError(f"Forbidden summary key: {key}")
            assert_forbidden_keys(nested)
    elif isinstance(value, list):
        for nested in value:
            assert_forbidden_keys(nested)


def main() -> None:
    args = parse_args()
    result_path = OUTPUT_DIR / f"results_{args.subset}.jsonl"
    summary_path = OUTPUT_DIR / f"summary_{args.subset}.json"
    records = read_results(result_path, args.subset)
    by_source_subset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_source_subset[record["dataset"]["source_subset"]].append(record)
    summary = {
        "summary_schema_version": "1.0",
        "experiment_id": "tda_trace_pairs",
        "dataset_config": args.subset,
        "source_file": str(result_path.relative_to(result_path.parents[2])),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "definitions": {
            "score_type": "out_of_fold_ols_ranking_score",
            "tie_tolerance": TIE_TOLERANCE,
            "readers": list(READERS),
            "primary_comparison": "tda28_plus_format5_minus_format5",
        },
        "bootstrap": {
            "unit": "problem_id_with_all_model_groups",
            "samples": BOOTSTRAP_SAMPLES,
            "base_seed": BOOTSTRAP_SEED,
            "interval": "percentile_95",
            "bootstrap_se_definition": "sample standard deviation of bootstrap estimates",
        },
        "overall": summarize_partition(records, BOOTSTRAP_SEED),
        "by_source_subset": {
            source_subset: summarize_partition(
                subset_records, BOOTSTRAP_SEED + 100 + index
            )
            for index, (source_subset, subset_records) in enumerate(
                sorted(by_source_subset.items())
            )
        },
    }
    assert_forbidden_keys(summary)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Analyzed {len(records):,} groups from {result_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
