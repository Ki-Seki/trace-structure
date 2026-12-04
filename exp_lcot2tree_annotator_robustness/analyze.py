"""Summarize the annotator-robustness comparison with grouped bootstrap."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


EXPERIMENT_ID = "lcot2tree_annotator_robustness"
SUBSET = "openr1-math"
BOOTSTRAP_SAMPLES = 5_000
BOOTSTRAP_SEED = 42
TIE_TOLERANCE = 1e-12
REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = (
    REPO_ROOT / "experiment_outputs" / "exp_lcot2tree_annotator_robustness"
)
RESULT_PATH = OUTPUT_DIR / f"results_{SUBSET}.jsonl"
TRAINING_SUMMARY_PATH = OUTPUT_DIR / "training_summary.json"
SUMMARY_PATH = OUTPUT_DIR / "summary.json"
REFERENCE_RESULTS_PATH = (
    REPO_ROOT
    / "experiment_outputs"
    / "exp_lcot2tree_trace_pairs"
    / f"results_{SUBSET}.jsonl"
)


def read_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    with path.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if not records:
        raise ValueError(f"No rows found in {path}")
    return records


def seed_fraction_rows(
    records: list[dict[str, Any]], score_key: str, seeds: list[str]
) -> tuple[list[str], np.ndarray]:
    problems: list[str] = []
    rows: list[list[float]] = []
    for record in records:
        scores = record[score_key]
        wins = losses = ties = 0.0
        for seed in seeds:
            diff = (
                scores["positive"][seed] - scores["negative"][seed]
            )
            if diff > TIE_TOLERANCE:
                wins += 1.0
            elif diff < -TIE_TOLERANCE:
                losses += 1.0
            else:
                ties += 1.0
        count = float(len(seeds))
        problems.append(record["dataset"]["problem_id"])
        rows.append([wins / count, losses / count, ties / count])
    return problems, np.asarray(rows, dtype=np.float64)


def bootstrap_metric(
    problems: list[str], outcomes: np.ndarray
) -> dict[str, Any]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, problem in enumerate(problems):
        grouped[problem].append(index)
    names = list(grouped)
    per_problem = np.zeros((len(names), 4), dtype=np.float64)
    for row, name in enumerate(names):
        indices = grouped[name]
        per_problem[row, 0] = len(indices)
        per_problem[row, 1:] = outcomes[indices].sum(axis=0)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    strict = np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
    ties = np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
    for start in range(0, BOOTSTRAP_SAMPLES, 200):
        stop = min(start + 200, BOOTSTRAP_SAMPLES)
        sampled = rng.integers(
            0, len(names), size=(stop - start, len(names)), dtype=np.int32
        )
        counts = per_problem[:, 0][sampled].sum(axis=1)
        strict[start:stop] = per_problem[:, 1][sampled].sum(axis=1) / counts
        ties[start:stop] = per_problem[:, 3][sampled].sum(axis=1) / counts
    return {
        "strict_pairwise_accuracy": {
            "sample_value": float(outcomes[:, 0].sum() / len(outcomes)),
            "bootstrap_se": float(strict.std(ddof=1)),
            "ci95": [
                float(np.quantile(strict, 0.025)),
                float(np.quantile(strict, 0.975)),
            ],
        },
        "tie_rate": {
            "sample_value": float(outcomes[:, 2].sum() / len(outcomes)),
            "bootstrap_se": float(ties.std(ddof=1)),
        },
    }


def paired_swap_difference(
    common: list[dict[str, Any]], seeds: list[str]
) -> dict[str, Any]:
    """Problem-grouped bootstrap of (swapped win rate - reference win rate)."""
    problems, reference = seed_fraction_rows(common, "reference_gatv2_scores", seeds)
    _, swapped = seed_fraction_rows(common, "swapped_gatv2_scores", seeds)
    deltas = swapped[:, 0] - reference[:, 0]
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, problem in enumerate(problems):
        grouped[problem].append(index)
    names = list(grouped)
    per_problem = np.zeros((len(names), 2), dtype=np.float64)
    for row, name in enumerate(names):
        indices = grouped[name]
        per_problem[row, 0] = len(indices)
        per_problem[row, 1] = deltas[indices].sum()
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    estimates = np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
    for start in range(0, BOOTSTRAP_SAMPLES, 200):
        stop = min(start + 200, BOOTSTRAP_SAMPLES)
        sampled = rng.integers(
            0, len(names), size=(stop - start, len(names)), dtype=np.int32
        )
        counts = per_problem[:, 0][sampled].sum(axis=1)
        estimates[start:stop] = per_problem[:, 1][sampled].sum(axis=1) / counts
    return {
        "definition": "swapped minus reference strict win rate, same pairs",
        "sample_value": float(deltas.mean()),
        "bootstrap_se": float(estimates.std(ddof=1)),
        "ci95": [
            float(np.quantile(estimates, 0.025)),
            float(np.quantile(estimates, 0.975)),
        ],
    }


def format5_subset_reference(group_ids: set[str]) -> dict[str, Any]:
    """Format5 strict win rate from the published results on the same groups."""
    wins = ties = total = 0
    for record in read_results(REFERENCE_RESULTS_PATH):
        if record["dataset"]["group_id"] not in group_ids:
            continue
        if not record["cv"]["eligible"]:
            continue
        difference = float(record["readers"]["format5"]["difference"])
        total += 1
        if difference > TIE_TOLERANCE:
            wins += 1
        elif abs(difference) <= TIE_TOLERANCE:
            ties += 1
    return {
        "reader": "format5_published_oof_scores",
        "pair_count": total,
        "strict_pairwise_accuracy": wins / total if total else None,
        "tie_rate": ties / total if total else None,
    }


def paired_stat(
    records: list[dict[str, Any]], key: str
) -> dict[str, Any]:
    reference: list[float] = []
    swapped: list[float] = []
    for record in records:
        for side in ("positive", "negative"):
            ref_value = record["reference"][side].get(key)
            swap_value = record["swapped"][side].get(key)
            if ref_value is None or swap_value is None:
                continue
            reference.append(float(ref_value))
            swapped.append(float(swap_value))
    ref = np.asarray(reference)
    swp = np.asarray(swapped)
    return {
        "trace_count": int(ref.size),
        "reference_mean": float(ref.mean()) if ref.size else None,
        "swapped_mean": float(swp.mean()) if swp.size else None,
        "mean_absolute_difference": (
            float(np.abs(ref - swp).mean()) if ref.size else None
        ),
        "spearman_r": (
            float(
                np.corrcoef(
                    np.argsort(np.argsort(ref)), np.argsort(np.argsort(swp))
                )[0, 1]
            )
            if ref.size >= 3
            else None
        ),
    }


def main() -> None:
    records = read_results(RESULT_PATH)
    training = json.loads(TRAINING_SUMMARY_PATH.read_text(encoding="utf-8"))
    seeds = [str(seed) for seed in training["seeds"]]

    swapped_valid = [
        record
        for record in records
        if record["swapped"]["positive"]["status"] == "ok"
        and record["swapped"]["negative"]["status"] == "ok"
    ]
    common = [
        record
        for record in swapped_valid
        if record["reference_gatv2_scores"] is not None
        and record["swapped_gatv2_scores"] is not None
        and all(
            np.isfinite(list(record["swapped_gatv2_scores"][side][seed] for seed in seeds)).all()
            for side in ("positive", "negative")
        )
    ]
    reference_problems, reference_outcomes = seed_fraction_rows(
        common, "reference_gatv2_scores", seeds
    )
    swapped_problems, swapped_outcomes = seed_fraction_rows(
        common, "swapped_gatv2_scores", seeds
    )

    both_single_reference = sum(
        record["reference"]["positive"]["thought_count"] == 1
        and record["reference"]["negative"]["thought_count"] == 1
        for record in records
    )

    summary = {
        "summary_schema_version": "1.0",
        "experiment_id": EXPERIMENT_ID,
        "dataset_config": SUBSET,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "bootstrap": {
            "unit": "problem_id_group",
            "samples": BOOTSTRAP_SAMPLES,
            "base_seed": BOOTSTRAP_SEED,
        },
        "subset": {
            "selected_groups": len(records),
            "swapped_valid_pairs": len(swapped_valid),
            "comparison_pairs": len(common),
            "both_single_thought_reference_pairs": both_single_reference,
        },
        "reproduction_of_published_scores": training["reproduction"],
        "fixed_reader_swap": {
            "definition": (
                "identical retrained fold-and-seed GATv2 readers score the "
                "same problems under DeepSeek trees and GPT-5.4 trees"
            ),
            "reference_trees": bootstrap_metric(
                reference_problems, reference_outcomes
            ),
            "swapped_trees": bootstrap_metric(swapped_problems, swapped_outcomes),
            "paired_difference": paired_swap_difference(common, seeds),
            "format5_same_groups": format5_subset_reference(
                {record["dataset"]["group_id"] for record in common}
            ),
        },
        "tree_shape_agreement": {
            key: paired_stat(swapped_valid, key)
            for key in (
                "thought_count",
                "graph_node_count",
                "max_depth",
                "directed_edge_count",
            )
        },
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary["subset"], indent=1))
    print("reproduction:", json.dumps(summary["reproduction_of_published_scores"]))
    for name in ("reference_trees", "swapped_trees"):
        block = summary["fixed_reader_swap"][name]
        acc = block["strict_pairwise_accuracy"]
        print(
            f"{name}: acc={acc['sample_value']:.4f}±{acc['bootstrap_se']:.4f} "
            f"ci={[round(v, 4) for v in acc['ci95']]}"
        )
    print(f"Wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
