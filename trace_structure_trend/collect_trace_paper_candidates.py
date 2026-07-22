#!/usr/bin/env python3
"""Collect a broad arXiv candidate pool for post-hoc reasoning-trace research.

The script maximizes recall. Inclusion decisions are deliberately kept outside
this collector and recorded in the reviewed corpus used by the figure.
"""

from __future__ import annotations

import argparse
import csv
import html
import re
import time
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlencode

import requests


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = SCRIPT_DIR / "trace_paper_candidate_pool.csv"
CUTOFF = date(2026, 6, 30)
LOWER_BOUND = date(2022, 1, 1)
SEARCH_ENDPOINT = "https://arxiv.org/search/"

# These queries intentionally overlap. Their union covers papers that describe
# the same object as a trace, chain, path, trajectory, graph, or thought process.
# The page limits are generous enough to reach 2022 for broad queries while
# bounding the request count. Pagination stops early once a page is pre-2022.
QUERY_SPECS = (
    ('"reasoning trace"', "all", 12),
    ('"long chain-of-thought"', "all", 4),
    ("reasoning topology", "title", 1),
    ("reasoning graph", "title", 9),
    ("reasoning trajectory", "title", 2),
    ("reasoning path", "title", 2),
    ("chain-of-thought structure", "title", 1),
    ("chain-of-thought graph", "title", 1),
    ("chain-of-thought tree", "title", 1),
    ("reasoning step segmentation", "title", 1),
)

TRACE_TERMS = (
    "reasoning trace",
    "reasoning chain",
    "chain-of-thought",
    "chain of thought",
    "long cot",
    "reasoning path",
    "reasoning trajectory",
    "thought process",
)

STRUCTURE_TERMS = (
    "structure",
    "structural",
    "graph",
    "tree",
    "topolog",
    "trajectory",
    "path",
    "segment",
    "decompos",
    "discourse",
    "operator",
    "transition",
    "dynamics",
    "failure mode",
    "error pattern",
    "verification",
    "process reward",
    "monitor",
    "interpret",
    "analy",
)

MODEL_TERMS = (
    "large language model",
    "language model",
    "llm",
    "lrm",
    "reasoning model",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="Parse qNN_pNN.html pages from a previously downloaded search cache.",
    )
    parser.add_argument("--delay", type=float, default=3.0)
    parser.add_argument("--size", type=int, default=100)
    return parser.parse_args()


def strip_markup(value: str) -> str:
    value = re.sub(r"<[^>]+>", " ", value)
    return " ".join(html.unescape(value).split())


def extract_text(block: str, pattern: str) -> str:
    match = re.search(pattern, block, flags=re.DOTALL | re.IGNORECASE)
    return strip_markup(match.group(1)) if match else ""


def parse_results(page: str) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    blocks = re.findall(
        r'<li class="arxiv-result">(.*?)</li>', page, flags=re.DOTALL
    )
    for block in blocks:
        id_match = re.search(r"arxiv\.org/abs/([0-9]{4}\.[0-9]{4,5})", block)
        date_match = re.search(
            r"Submitted</span>\s*([0-9]{1,2}\s+[A-Za-z]+,\s+[0-9]{4})",
            block,
        )
        if not id_match or not date_match:
            continue
        abstract = extract_text(
            block,
            r'<span class="abstract-full[^>]*>(.*?)<a class="is-size-7"',
        )
        if not abstract:
            abstract = extract_text(block, r'<p class="abstract mathjax">(.*?)</p>')
        records.append(
            {
                "arxiv_id": id_match.group(1),
                "search_display_date": datetime.strptime(
                    date_match.group(1), "%d %B, %Y"
                ).date().isoformat(),
                "title": extract_text(
                    block, r'<p class="title is-5 mathjax">(.*?)</p>'
                ),
                "abstract": abstract,
                "authors": extract_text(block, r'<p class="authors">(.*?)</p>').removeprefix(
                    "Authors:"
                ).strip(),
                "source_url": f"https://arxiv.org/abs/{id_match.group(1)}",
            }
        )
    return records


def relevance_score(record: dict[str, str]) -> tuple[int, str]:
    title = record["title"].casefold()
    text = f"{record['title']} {record['abstract']}".casefold()
    matched: list[str] = []
    score = 0
    if any(term in title for term in TRACE_TERMS):
        score += 4
        matched.append("trace_in_title")
    elif any(term in text for term in TRACE_TERMS):
        score += 2
        matched.append("trace_in_text")
    if any(term in title for term in STRUCTURE_TERMS):
        score += 4
        matched.append("structure_in_title")
    elif any(term in text for term in STRUCTURE_TERMS):
        score += 2
        matched.append("structure_in_text")
    if any(term in text for term in MODEL_TERMS):
        score += 2
        matched.append("language_model")
    return score, ";".join(matched)


def fetch_query(
    session: requests.Session,
    query: str,
    searchtype: str,
    size: int,
    start: int,
) -> list[dict[str, str]]:
    params = {
        "query": query,
        "searchtype": searchtype,
        "abstracts": "show",
        "order": "-announced_date_first",
        "size": str(size),
        "start": str(start),
    }
    url = f"{SEARCH_ENDPOINT}?{urlencode(params)}"
    last_error: requests.RequestException | None = None
    for attempt in range(3):
        try:
            response = session.get(url, timeout=60)
            response.raise_for_status()
            return parse_results(response.text)
        except requests.RequestException as error:
            last_error = error
            if attempt < 2:
                time.sleep(8.0 * (attempt + 1))
    assert last_error is not None
    raise last_error


def main() -> None:
    args = parse_args()
    if not 1 <= args.size <= 200:
        raise ValueError("--size must be between 1 and 200")

    session = requests.Session()
    session.headers.update(
        {"User-Agent": "trace-structure-literature-audit/1.0 (academic use)"}
    )
    merged: dict[str, dict[str, str]] = {}
    matched_queries: defaultdict[str, set[str]] = defaultdict(set)

    for query_index, (query, searchtype, page_limit) in enumerate(
        QUERY_SPECS, start=1
    ):
        for page_index in range(page_limit):
            start = page_index * args.size
            if args.cache_dir:
                cache_path = args.cache_dir / (
                    f"q{query_index - 1:02d}_p{page_index:02d}.html"
                )
                if not cache_path.exists():
                    raise FileNotFoundError(cache_path)
                records = parse_results(cache_path.read_text(encoding="utf-8"))
            else:
                try:
                    records = fetch_query(
                        session, query, searchtype, args.size, start
                    )
                except requests.RequestException as error:
                    print(
                        f"[{query_index:02d}/{len(QUERY_SPECS)}] {query} "
                        f"page {page_index + 1}: skipped ({error})",
                        flush=True,
                    )
                    break
            print(
                f"[{query_index:02d}/{len(QUERY_SPECS)}] {query} "
                f"page {page_index + 1}: {len(records)} results",
                flush=True,
            )
            if not records:
                break
            page_dates = [date.fromisoformat(row["search_display_date"]) for row in records]
            for record in records:
                id_year = 2000 + int(record["arxiv_id"][:2])
                id_month = int(record["arxiv_id"][2:4])
                id_month_date = date(id_year, id_month, 1)
                if not LOWER_BOUND <= id_month_date <= date(CUTOFF.year, CUTOFF.month, 1):
                    continue
                merged[record["arxiv_id"]] = record
                matched_queries[record["arxiv_id"]].add(
                    f"{searchtype}:{query}"
                )
            if min(page_dates) < LOWER_BOUND:
                break
            if not args.cache_dir:
                time.sleep(args.delay)

    rows: list[dict[str, str | int]] = []
    for arxiv_id, record in merged.items():
        score, signals = relevance_score(record)
        rows.append(
            {
                **record,
                "relevance_score": score,
                "relevance_signals": signals,
                "matched_query_count": len(matched_queries[arxiv_id]),
                "matched_queries": " || ".join(sorted(matched_queries[arxiv_id])),
            }
        )
    rows.sort(
        key=lambda row: (
            -int(row["relevance_score"]),
            -int(row["matched_query_count"]),
            str(row["search_display_date"]),
            str(row["arxiv_id"]),
        )
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "arxiv_id",
        "search_display_date",
        "title",
        "authors",
        "abstract",
        "relevance_score",
        "relevance_signals",
        "matched_query_count",
        "matched_queries",
        "source_url",
    ]
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} unique candidates to {args.output}")


if __name__ == "__main__":
    main()
