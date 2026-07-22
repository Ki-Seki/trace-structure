#!/usr/bin/env python3
"""Generate a single-column trend figure for post-hoc reasoning-trace research."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator


FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = FIGURE_DIR / "trace_structure_trend_data.csv"
CANDIDATE_POOL = FIGURE_DIR / "trace_paper_candidate_pool.csv"
CUTOFF = date(2026, 6, 30)
START = date(2022, 1, 1)

CATEGORIES = (
    "graph_topology",
    "semantic_steps",
    "trace_dynamics",
)

COLORS = {
    "graph_topology": "#4477AA",
    "semantic_steps": "#CCBB44",
    "trace_dynamics": "#AA3377",
    "trend_fill": "#7EA9C4",
    "trend_line": "#285D82",
    "milestone": "#3F8778",
    "audit": "#D39A32",
    "ink": "#24323A",
    "muted": "#66737A",
    "grid": "#DDE3E6",
    "axis": "#92999D",
    "paper": "#FFFFFF",
}

MILESTONES = (
    (date(2022, 1, 28), "CoT", 26, 19),
    (date(2024, 2, 5), "GRPO", -8, 23),
    (date(2025, 1, 22), "DeepSeek-R1", -31, 21),
)

AUDITED_WORKS = (
    ("2505.22148", "LCoT2Tree", -34, 19),
    ("2510.20665", "TDA", -12, 23),
    ("2603.27977", "SARL", -19, 11),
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
    parser.add_argument("--output-dir", type=Path, default=FIGURE_DIR)
    parser.add_argument("--check", action="store_true")
    return parser.parse_args()


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["TeX Gyre Termes", "Tinos", "DejaVu Serif"],
            "font.size": 7.5,
            "axes.labelsize": 7.4,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "axes.linewidth": 0.65,
            "axes.edgecolor": COLORS["axis"],
            "axes.labelcolor": COLORS["ink"],
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "text.color": COLORS["ink"],
            "figure.facecolor": COLORS["paper"],
            "axes.facecolor": COLORS["paper"],
            "savefig.facecolor": COLORS["paper"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )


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
        raise AssertionError("A paper falls outside the plotted date range")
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
    required_ids = {paper_id for paper_id, *_ in AUDITED_WORKS}
    if not required_ids.issubset(ids):
        raise AssertionError("An audited paper is missing from the corpus")


def half_year_center(label: str) -> date:
    year = int(label[:4])
    month = 4 if label.endswith("H1") else 10
    return date(year, month, 1)


def compact_half_year_label(label: str) -> str:
    return f"{label[2:4]}{label[-2:]}"


def half_year_trend(
    rows: list[dict[str, Any]],
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    new_counts, _ = aggregate_half_year(rows)
    labels = list(EXPECTED_HALF_YEAR_TOTALS)
    centers = np.asarray(
        [mdates.date2num(half_year_center(label)) for label in labels],
        dtype=float,
    )
    totals = np.asarray(
        [sum(new_counts[label].values()) for label in labels],
        dtype=float,
    )
    knot_x = np.concatenate(
        (
            [mdates.date2num(START)],
            centers,
            [mdates.date2num(CUTOFF)],
        )
    )
    knot_y = np.concatenate(([totals[0]], totals, [totals[-1]]))
    dense_x = np.linspace(knot_x[0], knot_x[-1], 900)
    trend = np.clip(PchipInterpolator(knot_x, knot_y)(dense_x), 0.0, None)
    return labels, centers, totals, np.column_stack((dense_x, trend))


def value_at(
    dense_x: np.ndarray, total: np.ndarray, target_date: date
) -> float:
    return float(np.interp(mdates.date2num(target_date), dense_x, total))


def draw_figure(rows: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    apply_style()
    _, _, totals, _ = half_year_trend(rows)
    display_totals = np.asarray([totals[:6].sum(), *totals[6:]], dtype=float)
    x_positions = np.arange(len(display_totals), dtype=float)
    display_labels = ("22H1-24H2", "25H1", "25H2", "26H1")

    fig, ax = plt.subplots(figsize=(3.38, 2.15))
    bars = ax.bar(
        x_positions,
        display_totals,
        width=0.68,
        color=COLORS["trend_fill"],
        alpha=0.52,
        edgecolor="none",
        zorder=2,
    )
    bars[0].set_alpha(0.28)
    ax.plot(
        x_positions[:2],
        display_totals[:2],
        color=COLORS["trend_line"],
        linewidth=1.0,
        linestyle=(0, (2, 2)),
        solid_capstyle="round",
        zorder=5,
    )
    ax.plot(
        x_positions[1:],
        display_totals[1:],
        color=COLORS["trend_line"],
        linewidth=1.25,
        solid_capstyle="round",
        zorder=5,
    )
    ax.scatter(
        x_positions,
        display_totals,
        s=14,
        facecolor=COLORS["paper"],
        edgecolor=COLORS["trend_line"],
        linewidth=0.8,
        zorder=6,
    )
    for x_value, y_value in zip(x_positions, display_totals, strict=True):
        ax.annotate(
            f"{int(round(y_value))}{' total' if x_value == 0 else ''}",
            xy=(x_value, y_value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=6.1,
            fontweight="bold",
            color=COLORS["ink"],
            zorder=7,
        )

    for x_value, y_value, label in (
        (x_positions[0], 0.9, "CoT  |  GRPO"),
        (x_positions[1], 1.2, "DeepSeek-R1"),
    ):
        ax.text(
            x_value,
            y_value,
            label,
            ha="center",
            va="bottom",
            fontsize=5.6,
            fontweight="bold",
            color=COLORS["milestone"],
            zorder=8,
        )
    for x_value, y_value, label in (
        (x_positions[1], 12.0, "LCoT2Tree"),
        (x_positions[2], 15.0, "TDA"),
        (x_positions[3], 31.5, "SARL"),
    ):
        ax.text(
            x_value,
            y_value,
            label,
            ha="center",
            va="center",
            fontsize=5.7,
            fontweight="bold",
            color=COLORS["audit"],
            zorder=8,
        )

    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0, 42)
    ax.set_ylabel("Number of papers")
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xticks(x_positions)
    ax.set_xticklabels(display_labels)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.55, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLORS["axis"])
    ax.spines["bottom"].set_color(COLORS["axis"])
    ax.tick_params(axis="both", length=2.5, width=0.55)
    ax.text(
        0.015,
        0.925,
        "75 studies  |  through Jun 2026",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.3,
        color=COLORS["muted"],
        zorder=10,
    )

    fig.subplots_adjust(left=0.16, right=0.985, top=0.98, bottom=0.16)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "trace_structure_research_trend.pdf"
    png_path = output_dir / "trace_structure_research_trend.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    return [pdf_path, png_path]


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
    outputs: list[Path],
    rows: list[dict[str, Any]],
    output_dir: Path,
) -> Path:
    new_counts, cumulative = aggregate_half_year(rows)
    payload = {
        "schema_version": "2.0",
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
                "date": item[0].isoformat(),
                "label": item[1],
                "role": "historical milestone",
            }
            for item in MILESTONES
        ],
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
        "outputs": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in outputs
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
    outputs = draw_figure(rows, args.output_dir)
    manifest = write_manifest(args.data, outputs, rows, args.output_dir)
    if args.check:
        if any(path.stat().st_size == 0 for path in [*outputs, manifest]):
            raise AssertionError("An output file is empty")
    print(f"Validated {len(rows)} reviewed papers through {CUTOFF.isoformat()}.")
    for path in [*outputs, manifest]:
        print(path)


if __name__ == "__main__":
    main()
