"""Rank-stability analysis over resampled pair selections.

For each data configuration and each pair salt (the published ``v1`` plus the
alternative salts built by ``run.sh``), compute the strict pairwise accuracy
of SARL, TDA28, and the three simple baselines, then check whether the
method ordering of the published audit table is preserved.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPO_ROOT / "experiment_outputs"
RESAMPLING_ROOT = OUTPUT_ROOT / "exp_pair_resampling"
SUMMARY_PATH = RESAMPLING_ROOT / "summary.json"
TIE_TOLERANCE = 1e-12
SALT_TAGS = ("v2", "v3")
SUBSETS = (
    "openr1-math",
    "acemath-mixed",
    "opencode-reasoning2",
    "general-agentbench",
)
METHODS = ("SARL", "TDA28", "Length-only", "Length4", "Format5")


def iter_jsonl(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def sarl_pair_acc(path: Path) -> tuple[float, int]:
    wins = total = 0
    for record in iter_jsonl(path):
        if (
            record["positive"]["status"] == "ok"
            and record["negative"]["status"] == "ok"
        ):
            total += 1
            difference = float(record["positive"]["score"]) - float(
                record["negative"]["score"]
            )
            wins += int(difference > TIE_TOLERANCE)
    return wins / total, total


def tda_pair_acc(path: Path) -> tuple[float, int]:
    wins = total = 0
    for record in iter_jsonl(path):
        if record["cv"]["eligible"]:
            total += 1
            wins += int(
                float(record["readers"]["tda28"]["difference"]) > TIE_TOLERANCE
            )
    return wins / total, total


def baseline_pair_acc(path: Path, reader: str) -> tuple[float, int]:
    wins = total = 0
    for record in iter_jsonl(path):
        if record.get("record_type") != "pair_prediction":
            continue
        total += 1
        difference = float(record["positive"]["oof_scores"][reader]) - float(
            record["negative"]["oof_scores"][reader]
        )
        wins += int(difference > TIE_TOLERANCE)
    return wins / total, total


def collect(tag: str | None, subset: str) -> dict[str, Any]:
    """tag=None reads the published v1 outputs; otherwise the resampled run."""
    if tag is None:
        sarl_path = OUTPUT_ROOT / "exp_sarl_trace_pairs" / f"results_{subset}.jsonl"
        tda_path = OUTPUT_ROOT / "exp_tda_trace_pairs" / f"results_{subset}.jsonl"
        base_path = (
            OUTPUT_ROOT
            / "exp_simple_baselines_trace_pairs"
            / f"results_{subset}.jsonl"
        )
    else:
        sarl_path = RESAMPLING_ROOT / tag / "sarl" / f"results_{subset}.jsonl"
        tda_path = RESAMPLING_ROOT / tag / "tda" / f"results_{subset}.jsonl"
        base_path = RESAMPLING_ROOT / tag / "baselines" / f"results_{subset}.jsonl"
    values: dict[str, Any] = {}
    values["SARL"], values["SARL_n"] = sarl_pair_acc(sarl_path)
    values["TDA28"], values["TDA28_n"] = tda_pair_acc(tda_path)
    for reader, name in (
        ("length-only", "Length-only"),
        ("length4", "Length4"),
        ("format5", "Format5"),
    ):
        values[name], values[f"{name}_n"] = baseline_pair_acc(base_path, reader)
    return values


def pairwise_order(values: dict[str, Any]) -> set[tuple[str, str]]:
    order: set[tuple[str, str]] = set()
    for left, right in combinations(METHODS, 2):
        if values[left] > values[right]:
            order.add((left, right))
        elif values[right] > values[left]:
            order.add((right, left))
    return order


def main() -> None:
    per_salt: dict[str, dict[str, dict[str, Any]]] = {}
    for tag in (None, *SALT_TAGS):
        label = tag or "v1"
        per_salt[label] = {}
        for subset in SUBSETS:
            per_salt[label][subset] = collect(tag, subset)
    stability: dict[str, Any] = {}
    for subset in SUBSETS:
        reference = pairwise_order(per_salt["v1"][subset])
        subset_entry: dict[str, Any] = {}
        for tag in SALT_TAGS:
            candidate = pairwise_order(per_salt[tag][subset])
            agreements = len(reference & candidate)
            comparisons = len(reference | candidate)
            flipped = sorted(
                f"{left}>{right}"
                for left, right in (reference - candidate)
            )
            subset_entry[tag] = {
                "pairwise_agreement": agreements / comparisons if comparisons else 1.0,
                "flipped_orderings": flipped,
            }
        stability[subset] = subset_entry
    summary = {
        "summary_schema_version": "1.0",
        "experiment_id": "pair_resampling",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "definitions": {
            "metric": "strict pairwise accuracy (point estimate, ties as failures)",
            "salts": {
                "v1": "reasoning-trace-pairs-v1 (published)",
                **{tag: f"reasoning-trace-pairs-{tag}" for tag in SALT_TAGS},
            },
            "stability": (
                "fraction of strict pairwise method orderings of the published "
                "run preserved under the resampled salt"
            ),
        },
        "pair_acc": per_salt,
        "rank_stability": stability,
    }
    RESAMPLING_ROOT.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for subset in SUBSETS:
        print(f"===== {subset}")
        for label in ("v1", *SALT_TAGS):
            values = per_salt[label][subset]
            cells = " ".join(
                f"{method}={100 * values[method]:.1f}" for method in METHODS
            )
            print(f"  {label}: {cells}")
        for tag in SALT_TAGS:
            entry = stability[subset][tag]
            print(
                f"  stability v1->{tag}: "
                f"{entry['pairwise_agreement']:.3f} "
                f"flips={entry['flipped_orderings']}"
            )
    print(f"Wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
