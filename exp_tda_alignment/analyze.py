"""Analyze the alignment reproduction: original objective plus proxy validity."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, pearsonr, spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


EXPERIMENT_ID = "tda_alignment"
BOOTSTRAP_SAMPLES = 5_000
BOOTSTRAP_SEED = 42
TIE_TOLERANCE = 1e-12
RANDOM_SEED = 42
GAMMAS = (0.25, 0.5, 1.0)
PRIMARY_GAMMA = 0.5
REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "experiment_outputs" / "exp_tda_alignment"
RESULT_PATH = OUTPUT_DIR / "results.jsonl"
TDA_RESULTS_PATH = (
    REPO_ROOT
    / "experiment_outputs"
    / "exp_tda_trace_pairs"
    / "results_openr1-math.jsonl"
)
SUMMARY_PATH = OUTPUT_DIR / "summary.json"
TDA_FEATURE_ORDER: list[str] | None = None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def alignment_score(record: dict[str, Any], side: str, gamma: float) -> float | None:
    entry = record[side]["alignments"].get(f"gamma_{gamma}")
    if entry is None:
        return None
    return float(entry["score"])


def bootstrap_ordering(
    problem_ids: list[str], differences: np.ndarray
) -> dict[str, Any]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, problem in enumerate(problem_ids):
        grouped[problem].append(index)
    problems = list(grouped)
    rows = []
    for problem in problems:
        values = differences[grouped[problem]]
        rows.append(
            (
                len(values),
                int(np.sum(values > TIE_TOLERANCE)),
                int(np.sum(values < -TIE_TOLERANCE)),
                int(np.sum(np.abs(values) <= TIE_TOLERANCE)),
            )
        )
    matrix = np.asarray(rows, dtype=np.float64)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    strict = np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
    conditional = np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
    for start in range(0, BOOTSTRAP_SAMPLES, 200):
        stop = min(start + 200, BOOTSTRAP_SAMPLES)
        sampled = rng.integers(
            0, len(problems), size=(stop - start, len(problems)), dtype=np.int32
        )
        counts = matrix[:, 0][sampled].sum(axis=1)
        wins = matrix[:, 1][sampled].sum(axis=1)
        losses = matrix[:, 2][sampled].sum(axis=1)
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


def alignment_as_score(records: list[dict[str, Any]], gamma: float) -> dict[str, Any]:
    problem_ids: list[str] = []
    differences: list[float] = []
    for record in records:
        positive = alignment_score(record, "positive", gamma)
        negative = alignment_score(record, "negative", gamma)
        if positive is None or negative is None:
            continue
        problem_ids.append(record["problem_id"])
        differences.append(positive - negative)
    values = np.asarray(differences, dtype=np.float64)
    wins = int(np.sum(values > TIE_TOLERANCE))
    losses = int(np.sum(values < -TIE_TOLERANCE))
    ties = int(np.sum(np.abs(values) <= TIE_TOLERANCE))
    non_tie = wins + losses
    return {
        "pair_count": len(values),
        "positive_wins": wins,
        "negative_wins": losses,
        "ties": ties,
        "strict_pairwise_accuracy": wins / len(values),
        "tie_rate": ties / len(values),
        "non_tie_conditional_win_rate": wins / non_tie if non_tie else None,
        "exact_sign_test": {
            "non_tied_pairs": non_tie,
            "two_sided_p_value": (
                float(binomtest(wins, non_tie, p=0.5).pvalue) if non_tie else 1.0
            ),
        },
        "bootstrap": bootstrap_ordering(problem_ids, values),
    }


def pooled_alignment_correctness(
    records: list[dict[str, Any]], gamma: float
) -> dict[str, Any]:
    scores: list[float] = []
    labels: list[int] = []
    for record in records:
        for side, label in (("positive", 1), ("negative", 0)):
            value = alignment_score(record, side, gamma)
            if value is not None:
                scores.append(value)
                labels.append(label)
    score_array = np.asarray(scores)
    label_array = np.asarray(labels)
    positive = score_array[label_array == 1]
    negative = score_array[label_array == 0]
    ranks = np.argsort(np.argsort(score_array))
    positive_rank_sum = float(ranks[label_array == 1].sum())
    auc = (
        positive_rank_sum - len(positive) * (len(positive) - 1) / 2
    ) / (len(positive) * len(negative))
    point_biserial = pearsonr(score_array, label_array)
    return {
        "trace_count": int(score_array.size),
        "pooled_auc": float(auc),
        "point_biserial_r": float(point_biserial.statistic),
        "point_biserial_p": float(point_biserial.pvalue),
        "mean_alignment_correct": float(positive.mean()),
        "mean_alignment_incorrect": float(negative.mean()),
    }


def load_tda_features() -> dict[str, dict[str, Any]]:
    global TDA_FEATURE_ORDER
    features: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(TDA_RESULTS_PATH):
        if not record["cv"]["eligible"]:
            continue
        if TDA_FEATURE_ORDER is None:
            TDA_FEATURE_ORDER = list(record["positive"]["tda28"])
        features[record["dataset"]["group_id"]] = {
            "problem_id": record["dataset"]["problem_id"],
            "positive": record["positive"]["tda28"],
            "negative": record["negative"]["tda28"],
        }
    return features


def original_objective_fit(
    records: list[dict[str, Any]],
    tda_features: dict[str, dict[str, Any]],
    gamma: float,
) -> dict[str, Any]:
    """Grouped OOF OLS: TDA28 features -> Smith-Waterman alignment score."""
    matrix: list[list[float]] = []
    targets: list[float] = []
    labels: list[int] = []
    groups: list[str] = []
    for record in records:
        entry = tda_features.get(record["group_id"])
        if entry is None:
            continue
        for side, label in (("positive", 1), ("negative", 0)):
            value = alignment_score(record, side, gamma)
            if value is None:
                continue
            matrix.append(
                [float(entry[side][name]) for name in TDA_FEATURE_ORDER]
            )
            targets.append(value)
            labels.append(label)
            groups.append(entry["problem_id"])
    features = np.asarray(matrix, dtype=np.float64)
    target_array = np.asarray(targets, dtype=np.float64)
    label_array = np.asarray(labels, dtype=np.int64)
    group_array = np.asarray(groups, dtype=object)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    predictions = np.full(target_array.shape, np.nan, dtype=np.float64)
    for train_index, test_index in splitter.split(
        features, label_array, groups=group_array
    ):
        model = make_pipeline(StandardScaler(), LinearRegression())
        model.fit(features[train_index], target_array[train_index])
        predictions[test_index] = model.predict(features[test_index])
    if not np.isfinite(predictions).all():
        raise AssertionError("OOF predictions are incomplete")
    residual = target_array - predictions
    total = target_array - target_array.mean()
    r_squared = 1.0 - float(residual @ residual) / float(total @ total)
    return {
        "observation_count": int(target_array.size),
        "oof_r2": r_squared,
        "oof_pearson_r": float(pearsonr(predictions, target_array).statistic),
        "oof_spearman_rho": float(spearmanr(predictions, target_array).statistic),
        "target_mean": float(target_array.mean()),
        "target_std": float(target_array.std(ddof=1)),
    }


def main() -> None:
    records = read_jsonl(RESULT_PATH)
    gold_found = sum(record["gold_found"] for record in records)
    tda_features = load_tda_features()
    summary: dict[str, Any] = {
        "summary_schema_version": "1.0",
        "experiment_id": EXPERIMENT_ID,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_groups": len(records),
        "gold_solution_found": gold_found,
        "bootstrap": {
            "unit": "problem_id_group",
            "samples": BOOTSTRAP_SAMPLES,
            "base_seed": BOOTSTRAP_SEED,
        },
        "original_objective": {},
        "alignment_as_correctness_score": {},
        "pooled_alignment_vs_correctness": {},
    }
    for gamma in GAMMAS:
        key = f"gamma_{gamma}"
        summary["original_objective"][key] = original_objective_fit(
            records, tda_features, gamma
        )
        summary["alignment_as_correctness_score"][key] = alignment_as_score(
            records, gamma
        )
        summary["pooled_alignment_vs_correctness"][key] = (
            pooled_alignment_correctness(records, gamma)
        )
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"gold found: {gold_found}/{len(records)}")
    for gamma in GAMMAS:
        key = f"gamma_{gamma}"
        fit = summary["original_objective"][key]
        score = summary["alignment_as_correctness_score"][key]
        pooled = summary["pooled_alignment_vs_correctness"][key]
        print(
            f"gamma={gamma}: fit R2={fit['oof_r2']:.3f} "
            f"rho={fit['oof_spearman_rho']:.3f} | "
            f"alignment-as-score PairAcc="
            f"{score['strict_pairwise_accuracy']:.4f}"
            f"±{score['bootstrap']['strict_pairwise_accuracy']['bootstrap_se']:.4f} "
            f"| pooled AUC={pooled['pooled_auc']:.3f}"
        )
    print(f"Wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
