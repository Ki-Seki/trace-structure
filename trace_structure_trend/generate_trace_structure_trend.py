#!/usr/bin/env python3
"""Validate the reviewed trace-structure corpus and write its manifest.

The trend figure itself is rendered by
``AuthorKit27/figures/generate_statistical_figures.py`` (the ``trend``
figure), which reads ``trace_structure_trend_data.csv`` directly. This
script owns the corpus side: it checks the reviewed paper list against the
inclusion protocol and publishes the manifest with counts, criteria, and
input hashes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any


CORPUS_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = CORPUS_DIR / "trace_structure_trend_data.csv"
CANDIDATE_POOL = CORPUS_DIR / "trace_paper_candidate_pool.csv"
CUTOFF = date(2026, 6, 30)
START = date(2022, 1, 1)

CATEGORIES = (
    "graph_topology",
    "semantic_steps",
    "trace_dynamics",
)

MILESTONES = (
    (date(2022, 1, 28), "CoT"),
    (date(2024, 2, 5), "GRPO"),
    (date(2025, 1, 22), "DeepSeek-R1"),
)

AUDITED_WORKS = (
    ("2505.22148", "LCoT2Tree"),
    ("2510.20665", "TDA"),
    ("2603.27977", "SARL"),
)

EXPECTED_CATEGORY_COUNTS = Counter(
    {
        "graph_topology": 36,
        "semantic_steps": 25,
        "trace_dynamics": 14,
    }
)

EXPECTED_HALF_YEAR_TOTALS = {
    "2022 H1": 0,
    "2022 H2": 0,
    "2023 H1": 1,
    "2023 H2": 1,
    "2024 H1": 1,
    "2024 H2": 2,
    "2025 H1": 15,
    "2025 H2": 18,
    "2026 H1": 37,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=CORPUS_DIR)
    parser.add_argument("--check", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_record_count(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def read_corpus(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            parsed = dict(row)
            parsed["first_submission_date"] = datetime.strptime(
                row["first_submission_date"], "%Y-%m-%d"
            ).date()
            rows.append(parsed)
    return rows


def half_year_label(value: date) -> str:
    return f"{value.year} {'H1' if value.month <= 6 else 'H2'}"


def validate(rows: list[dict[str, Any]]) -> None:
    if len(rows) != 75:
        raise AssertionError(f"Expected 75 papers, found {len(rows)}")
    ids = [row["arxiv_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise AssertionError("Duplicate arXiv IDs in reviewed corpus")
    if [row["first_submission_date"] for row in rows] != sorted(
        row["first_submission_date"] for row in rows
    ):
        raise AssertionError("Reviewed corpus must be sorted by first submission date")
    if any(row["category"] not in CATEGORIES for row in rows):
        raise AssertionError("Unexpected category in reviewed corpus")
    if Counter(row["category"] for row in rows) != EXPECTED_CATEGORY_COUNTS:
        raise AssertionError("Unexpected category totals")
    if any(not START <= row["first_submission_date"] <= CUTOFF for row in rows):
        raise AssertionError("A paper falls outside the covered date range")
    if any(
        row["source_url"] != f"https://arxiv.org/abs/{row['arxiv_id']}"
        for row in rows
    ):
        raise AssertionError("An arXiv source URL does not match its paper ID")
    half_year_counts = Counter(
        half_year_label(row["first_submission_date"]) for row in rows
    )
    observed = {
        label: half_year_counts.get(label, 0)
        for label in EXPECTED_HALF_YEAR_TOTALS
    }
    if observed != EXPECTED_HALF_YEAR_TOTALS:
        raise AssertionError(f"Unexpected half-year counts: {observed}")
    required_ids = {paper_id for paper_id, _ in AUDITED_WORKS}
    if not required_ids.issubset(ids):
        raise AssertionError("An audited paper is missing from the corpus")


def aggregate_half_year(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    labels = list(EXPECTED_HALF_YEAR_TOTALS)
    new_counts = {
        label: {category: 0 for category in CATEGORIES} for label in labels
    }
    for row in rows:
        new_counts[half_year_label(row["first_submission_date"])][
            row["category"]
        ] += 1
    running = {category: 0 for category in CATEGORIES}
    cumulative: dict[str, dict[str, int]] = {}
    for label in labels:
        for category in CATEGORIES:
            running[category] += new_counts[label][category]
        cumulative[label] = dict(running)
    return new_counts, cumulative


def write_manifest(
    data_path: Path,
    rows: list[dict[str, Any]],
    output_dir: Path,
) -> Path:
    new_counts, cumulative = aggregate_half_year(rows)
    payload = {
        "schema_version": "2.1",
        "cutoff": CUTOFF.isoformat(),
        "corpus_definition": (
            "Original studies in which an already generated natural-language reasoning "
            "trace, or its step-aligned representation, is a primary object of post-hoc "
            "structural, semantic, or trajectory-level analysis."
        ),
        "categories": {
            "graph_topology": (
                "Explicit graph, tree, topology, basin, or geometric trace representation."
            ),
            "semantic_steps": (
                "Explicit step, segment, operator, discourse, formal-role, or error-stage decomposition."
            ),
            "trace_dynamics": (
                "Trace-internal progression, divergence, information flow, or temporal behavior."
            ),
        },
        "excluded": [
            "generation-time search topologies such as ToT and GoT",
            "generic process reward models without trace-structure analysis",
            "papers that merely use or distill CoT traces",
            "input knowledge-graph reasoning and unrelated graph reasoning",
            "pure hidden-state analysis without a trace-aligned object",
            "surveys, datasets without a new trace-analysis method, and post-cutoff papers",
        ],
        "search_protocol": {
            "arxiv_queries": 10,
            "arxiv_result_pages": 34,
            "unique_candidates": csv_record_count(CANDIDATE_POOL),
            "candidate_pool": CANDIDATE_POOL.name,
            "citation_expansion": [
                "Evaluating Step-by-step Reasoning Traces: A Survey",
                "ReasoningFlow: Discourse Structures for Understanding LLM Reasoning Traces",
                "included-paper related-work and citation chains",
            ],
            "screening": (
                "Manual title and abstract screening, followed by method-text checks for "
                "ambiguous candidates and arXiv API verification of first submission dates."
            ),
            "deduplication_key": "arXiv ID",
            "date_field": "arXiv Atom API published field (first submission date)",
        },
        "paper_count": len(rows),
        "category_counts": dict(Counter(row["category"] for row in rows)),
        "half_year_new_counts": new_counts,
        "half_year_cumulative_counts": cumulative,
        "milestones_not_counted": [
            {
                "date": milestone_date.isoformat(),
                "label": label,
                "role": "historical milestone",
            }
            for milestone_date, label in MILESTONES
        ],
        "figure_rendering": (
            "AuthorKit27/figures/generate_statistical_figures.py (trend figure); "
            "output hashes are recorded in statistical_figures_manifest.json"
        ),
        "inputs": {
            data_path.name: {
                "bytes": data_path.stat().st_size,
                "sha256": sha256_file(data_path),
            },
            CANDIDATE_POOL.name: {
                "bytes": CANDIDATE_POOL.stat().st_size,
                "sha256": sha256_file(CANDIDATE_POOL),
            },
        },
    }
    manifest_path = output_dir / "trace_structure_research_trend_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return manifest_path


def main() -> None:
    args = parse_args()
    rows = read_corpus(args.data)
    validate(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = write_manifest(args.data, rows, args.output_dir)
    if args.check and manifest.stat().st_size == 0:
        raise AssertionError("The manifest file is empty")
    print(f"Validated {len(rows)} reviewed papers through {CUTOFF.isoformat()}.")
    print(manifest)


if __name__ == "__main__":
    main()
