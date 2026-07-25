"""Summarize the PRM800K TDA audit with grouped bootstrap statistics."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon


EXPERIMENT_ID = "tda_prm800k"
BOOTSTRAP_SAMPLES = 5_000
BOOTSTRAP_SEED = 42
TIE_TOLERANCE = 1e-12
VARIANTS = ("paper_segmentation", "prm_steps")
READERS = ("length4", "format5", "tda28", "tda28_plus_format5")
OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "experiment_outputs"
    / "exp_tda_prm800k"
)
RESULT_PATH = OUTPUT_DIR / "results.jsonl"
SUMMARY_PATH = OUTPUT_DIR / "summary.json"


def finite_float(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite value: {value}")
    return number


def read_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            question_id = record["source"]["question_id"]
            if question_id in seen:
                raise ValueError(f"Duplicate question at line {line_number}")
            seen.add(question_id)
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
        }
    mean = float(values.mean())
    standard_deviation = float(values.std(ddof=1)) if count >= 2 else None
    return {
        "sample_count": count,
        "sample_mean": mean,
        "sample_std": standard_deviation,
        "sample_median": float(np.median(values)),
    }


def bootstrap_distribution(values: np.ndarray) -> dict[str, Any]:
    if values.size == 0:
        return {"bootstrap_mean": None, "bootstrap_se": None, "ci95": [None, None]}
    return {
        "bootstrap_mean": float(values.mean()),
        "bootstrap_se": float(values.std(ddof=1)) if values.size >= 2 else 0.0,
        "ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
    }


def bootstrap_ordering(
    records: list[dict[str, Any]], differences: np.ndarray, seed: int
) -> dict[str, dict[str, Any]]:
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped_indices[record["source"]["question_id"]].append(index)
    questions = list(grouped_indices)
    rows = []
    for question in questions:
        indices = grouped_indices[question]
        values = differences[indices]
        rows.append(
            (
                len(indices),
                int(np.sum(values > TIE_TOLERANCE)),
                int(np.sum(values < -TIE_TOLERANCE)),
                int(np.sum(np.abs(values) <= TIE_TOLERANCE)),
            )
        )
    matrix = np.asarray(rows, dtype=np.float64)
    rng = np.random.default_rng(seed)
    estimates = {
        key: np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
        for key in (
            "strict_pairwise_accuracy",
            "tie_rate",
            "non_tie_conditional_win_rate",
        )
    }
    batch_size = 200
    for start in range(0, BOOTSTRAP_SAMPLES, batch_size):
        stop = min(start + batch_size, BOOTSTRAP_SAMPLES)
        sampled = rng.integers(
            0, len(questions), size=(stop - start, len(questions)), dtype=np.int32
        )
        counts = matrix[:, 0][sampled].sum(axis=1)
        wins = matrix[:, 1][sampled].sum(axis=1)
        losses = matrix[:, 2][sampled].sum(axis=1)
        ties = matrix[:, 3][sampled].sum(axis=1)
        estimates["strict_pairwise_accuracy"][start:stop] = wins / counts
        estimates["tie_rate"][start:stop] = ties / counts
        non_tie = wins + losses
        estimates["non_tie_conditional_win_rate"][start:stop] = np.where(
            non_tie > 0, wins / np.maximum(non_tie, 1), np.nan
        )
    output = {}
    for key, values in estimates.items():
        finite = values[np.isfinite(values)]
        output[key] = bootstrap_distribution(finite)
    return output


def reader_summary(
    records: list[dict[str, Any]], variant: str, reader: str
) -> dict[str, Any]:
    positive = np.asarray(
        [
            finite_float(record["readers"][variant][reader]["positive_score"])
            for record in records
        ],
        dtype=np.float64,
    )
    negative = np.asarray(
        [
            finite_float(record["readers"][variant][reader]["negative_score"])
            for record in records
        ],
        dtype=np.float64,
    )
    differences = positive - negative
    positive_wins = int(np.sum(differences > TIE_TOLERANCE))
    negative_wins = int(np.sum(differences < -TIE_TOLERANCE))
    ties = int(np.sum(np.abs(differences) <= TIE_TOLERANCE))
    if positive_wins + negative_wins + ties != len(differences):
        raise AssertionError("Pair outcomes do not sum to the valid cohort")
    non_ties = positive_wins + negative_wins
    sign_p_value = (
        float(binomtest(positive_wins, non_ties, p=0.5).pvalue) if non_ties else 1.0
    )
    nonzero = differences[np.abs(differences) > TIE_TOLERANCE]
    if nonzero.size:
        wilcoxon_result = wilcoxon(nonzero, alternative="two-sided")
        wilcoxon_stats = {
            "nonzero_pairs": int(nonzero.size),
            "statistic": float(wilcoxon_result.statistic),
            "two_sided_p_value": float(wilcoxon_result.pvalue),
        }
    else:
        wilcoxon_stats = {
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
            "non_tie_conditional_win_rate": (
                positive_wins / non_ties if non_ties else None
            ),
            "exact_sign_test": {
                "non_tied_pairs": non_ties,
                "two_sided_p_value": sign_p_value,
            },
            "paired_wilcoxon": wilcoxon_stats,
        },
        "bootstrap": bootstrap_ordering(records, differences, BOOTSTRAP_SEED),
    }


def matched_cardinality_diagnostics(
    records: list[dict[str, Any]], variant: str
) -> dict[str, Any]:
    """Pairwise identity diagnostics between positive and negative features."""
    step_equal = 0
    h0_count_equal = 0
    vector_equal = 0
    per_feature_zero_delta: dict[str, int] = defaultdict(int)
    feature_names: list[str] | None = None
    for record in records:
        positive = record["positive"]["variants"][variant]
        negative = record["negative"]["variants"][variant]
        if feature_names is None:
            feature_names = list(positive["tda28"])
        if len(positive["steps"]) == len(negative["steps"]):
            step_equal += 1
        if positive["tda28"]["h0_count"] == negative["tda28"]["h0_count"]:
            h0_count_equal += 1
        deltas = [
            abs(positive["tda28"][name] - negative["tda28"][name])
            for name in feature_names
        ]
        if all(delta == 0.0 for delta in deltas):
            vector_equal += 1
        for name, delta in zip(feature_names, deltas, strict=True):
            if delta == 0.0:
                per_feature_zero_delta[name] += 1
    count = len(records)
    return {
        "pair_count": count,
        "step_count_equal_pairs": step_equal,
        "step_count_equal_rate": step_equal / count,
        "h0_count_equal_pairs": h0_count_equal,
        "h0_count_equal_rate": h0_count_equal / count,
        "exact_feature_vector_equal_pairs": vector_equal,
        "per_feature_zero_delta_rate": {
            name: per_feature_zero_delta[name] / count
            for name in (feature_names or [])
        },
    }


def main() -> None:
    records = read_results(RESULT_PATH)
    summary: dict[str, Any] = {
        "summary_schema_version": "1.0",
        "experiment_id": EXPERIMENT_ID,
        "source_file": str(RESULT_PATH.relative_to(OUTPUT_DIR.parents[1])),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "definitions": {
            "score_type": "out_of_fold_ols_ranking_score",
            "tie_tolerance": TIE_TOLERANCE,
            "readers": list(READERS),
            "pairing": "same_problem_same_prefix_plus_one_or_minus_one_candidate",
        },
        "bootstrap": {
            "unit": "question_id_group",
            "samples": BOOTSTRAP_SAMPLES,
            "base_seed": BOOTSTRAP_SEED,
            "interval": "percentile_95",
            "bootstrap_se_definition": (
                "sample standard deviation of bootstrap estimates"
            ),
        },
        "variants": {},
    }
    for variant in VARIANTS:
        valid = [
            record
            for record in records
            if record["cv"].get(variant, {}).get("eligible")
        ]
        invalid = [record for record in records if record not in valid]
        exclusion_reasons: dict[str, int] = defaultdict(int)
        for record in invalid:
            for reason in record["cv"].get(variant, {}).get(
                "exclusion_reasons", ["missing"]
            ):
                exclusion_reasons[reason] += 1
        variant_summary: dict[str, Any] = {
            "selected_pair_count": len(records),
            "valid_pair_count": len(valid),
            "invalid_pair_count": len(records) - len(valid),
            "exclusion_reasons": dict(exclusion_reasons),
            "reader_metrics": {
                reader: reader_summary(valid, variant, reader)
                for reader in READERS
            },
            "pairwise_identity": matched_cardinality_diagnostics(valid, variant),
        }
        incremental = (
            variant_summary["reader_metrics"]["tda28_plus_format5"]["ordering"][
                "strict_pairwise_accuracy"
            ]
            - variant_summary["reader_metrics"]["format5"]["ordering"][
                "strict_pairwise_accuracy"
            ]
        )
        variant_summary["incremental_validity"] = {
            "comparison": "tda28_plus_format5_minus_format5",
            "strict_pairwise_accuracy_difference": incremental,
        }
        summary["variants"][variant] = variant_summary
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for variant in VARIANTS:
        block = summary["variants"][variant]
        print(f"===== {variant}: valid={block['valid_pair_count']}")
        for reader in READERS:
            ordering = block["reader_metrics"][reader]["ordering"]
            print(
                f"  {reader:>20}: acc={ordering['strict_pairwise_accuracy']:.4f} "
                f"tie={ordering['tie_rate']:.4f} "
                f"condwin={ordering['non_tie_conditional_win_rate']}"
            )
        identity = block["pairwise_identity"]
        print(
            f"  identity: step_eq={identity['step_count_equal_rate']:.4f} "
            f"h0_eq={identity['h0_count_equal_rate']:.4f} "
            f"vector_eq={identity['exact_feature_vector_equal_pairs']}"
        )
    print(f"Wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
