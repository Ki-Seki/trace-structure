#!/usr/bin/env python3
"""Build the manually screened post-hoc reasoning-trace research corpus."""

from __future__ import annotations

import argparse
import csv
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime
from pathlib import Path

import requests


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = SCRIPT_DIR / "trace_structure_trend_data.csv"
API_ENDPOINT = "https://export.arxiv.org/api/query"
CUTOFF = date(2026, 6, 30)
BATCH_SIZE = 40

# Inclusion requires a generated natural-language reasoning trace (or its
# step-aligned representations) to be a primary object of post-hoc analysis.
# The three categories are mutually exclusive primary-method labels.
REVIEWED: dict[str, str] = {
    # Explicit graph, tree, topology, or geometric representation.
    "2308.09267": "graph_topology",
    "2402.03268": "graph_topology",
    "2410.04415": "graph_topology",
    "2412.08281": "graph_topology",
    "2502.02362": "graph_topology",
    "2502.17026": "graph_topology",
    "2503.03979": "graph_topology",
    "2505.13890": "graph_topology",
    "2505.22148": "graph_topology",
    "2506.02532": "graph_topology",
    "2506.05744": "graph_topology",
    "2506.12509": "graph_topology",
    "2507.11408": "graph_topology",
    "2509.19284": "graph_topology",
    "2510.20665": "graph_topology",
    "2510.24299": "graph_topology",
    "2511.06437": "graph_topology",
    "2512.00831": "graph_topology",
    "2512.01020": "graph_topology",
    "2601.06002": "graph_topology",
    "2602.08498": "graph_topology",
    "2602.18905": "graph_topology",
    "2603.07078": "graph_topology",
    "2603.10384": "graph_topology",
    "2603.27977": "graph_topology",
    "2604.04942": "graph_topology",
    "2604.05643": "graph_topology",
    "2605.06308": "graph_topology",
    "2605.06840": "graph_topology",
    "2605.14358": "graph_topology",
    "2605.16824": "graph_topology",
    "2605.26172": "graph_topology",
    "2605.27715": "graph_topology",
    "2606.05402": "graph_topology",
    "2606.29067": "graph_topology",
    "2606.29876": "graph_topology",
    # Explicit step, segment, operator, discourse, or formal-role decomposition.
    "2306.03872": "semantic_steps",
    "2503.16385": "semantic_steps",
    "2504.07128": "semantic_steps",
    "2506.19143": "semantic_steps",
    "2509.01412": "semantic_steps",
    "2510.01069": "semantic_steps",
    "2511.04662": "semantic_steps",
    "2511.11187": "semantic_steps",
    "2512.00215": "semantic_steps",
    "2512.05943": "semantic_steps",
    "2601.03769": "semantic_steps",
    "2602.00425": "semantic_steps",
    "2602.15332": "semantic_steps",
    "2603.21286": "semantic_steps",
    "2604.04720": "semantic_steps",
    "2604.19001": "semantic_steps",
    "2605.11746": "semantic_steps",
    "2605.21127": "semantic_steps",
    "2605.27965": "semantic_steps",
    "2605.28301": "semantic_steps",
    "2605.29192": "semantic_steps",
    "2605.29656": "semantic_steps",
    "2606.06635": "semantic_steps",
    "2606.13603": "semantic_steps",
    "2606.24124": "semantic_steps",
    # Trace-internal behavior, progression, divergence, or temporal dynamics.
    "2502.03373": "trace_dynamics",
    "2503.01307": "trace_dynamics",
    "2504.20708": "trace_dynamics",
    "2505.05410": "trace_dynamics",
    "2508.16695": "trace_dynamics",
    "2510.13850": "trace_dynamics",
    "2510.19851": "trace_dynamics",
    "2510.26122": "trace_dynamics",
    "2512.06258": "trace_dynamics",
    "2601.23163": "trace_dynamics",
    "2602.01208": "trace_dynamics",
    "2603.14251": "trace_dynamics",
    "2603.18940": "trace_dynamics",
    "2606.05145": "trace_dynamics",
}

NAMESPACES = {
    "atom": "http://www.w3.org/2005/Atom",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--delay", type=float, default=3.0)
    return parser.parse_args()


def normalize_text(value: str | None) -> str:
    return " ".join((value or "").split())


def fetch_batch(session: requests.Session, arxiv_ids: list[str]) -> list[dict[str, str]]:
    response = session.get(
        API_ENDPOINT,
        params={
            "id_list": ",".join(arxiv_ids),
            "max_results": str(len(arxiv_ids)),
        },
        timeout=90,
    )
    response.raise_for_status()
    root = ET.fromstring(response.content)
    records: list[dict[str, str]] = []
    for entry in root.findall("atom:entry", NAMESPACES):
        raw_id = normalize_text(entry.findtext("atom:id", namespaces=NAMESPACES))
        arxiv_id = raw_id.rsplit("/", 1)[-1].split("v", 1)[0]
        published = normalize_text(
            entry.findtext("atom:published", namespaces=NAMESPACES)
        )
        authors = [
            normalize_text(author.findtext("atom:name", namespaces=NAMESPACES))
            for author in entry.findall("atom:author", NAMESPACES)
        ]
        records.append(
            {
                "arxiv_id": arxiv_id,
                "first_submission_date": datetime.fromisoformat(
                    published.replace("Z", "+00:00")
                ).date().isoformat(),
                "title": normalize_text(
                    entry.findtext("atom:title", namespaces=NAMESPACES)
                ),
                "authors": "; ".join(authors),
                "abstract": normalize_text(
                    entry.findtext("atom:summary", namespaces=NAMESPACES)
                ),
                "category": REVIEWED[arxiv_id],
                "source_url": f"https://arxiv.org/abs/{arxiv_id}",
            }
        )
    return records


def main() -> None:
    args = parse_args()
    session = requests.Session()
    session.headers.update(
        {"User-Agent": "trace-structure-literature-audit/1.0 (academic use)"}
    )

    arxiv_ids = sorted(REVIEWED)
    records: list[dict[str, str]] = []
    for start in range(0, len(arxiv_ids), BATCH_SIZE):
        batch = arxiv_ids[start : start + BATCH_SIZE]
        records.extend(fetch_batch(session, batch))
        print(
            f"Fetched metadata for {min(start + len(batch), len(arxiv_ids))}/"
            f"{len(arxiv_ids)} papers",
            flush=True,
        )
        if start + BATCH_SIZE < len(arxiv_ids):
            time.sleep(args.delay)

    returned_ids = {record["arxiv_id"] for record in records}
    missing = sorted(set(REVIEWED) - returned_ids)
    if missing:
        raise AssertionError(f"Missing arXiv records: {missing}")
    if len(records) != len(REVIEWED):
        raise AssertionError("The API returned duplicate records")
    if any(
        date.fromisoformat(record["first_submission_date"]) > CUTOFF
        for record in records
    ):
        raise AssertionError("Reviewed corpus contains a paper after the cutoff")

    records.sort(key=lambda row: (row["first_submission_date"], row["arxiv_id"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "arxiv_id",
        "first_submission_date",
        "title",
        "authors",
        "category",
        "abstract",
        "source_url",
    ]
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {len(records)} reviewed papers to {args.output}")


if __name__ == "__main__":
    main()
