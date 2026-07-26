"""Reproduce The-Shape-of-Reasoning's original alignment objective on OpenR1.

The audited paper predicts the Smith--Waterman local alignment between a
model reasoning trace and the expert (gold) solution from topological
features, and treats that alignment as an automatic trace-quality signal.
This experiment reproduces the original objective on our OpenR1 cohort so
that the target swap in the main audit (alignment -> binary correctness) is
anchored:

* segmentation, embedding model, and revisions are byte-identical to
  ``exp_tda_trace_pairs/exp.py``;
* both the model trace and the gold solution are segmented with the same
  rule-based segmenter and embedded step-by-step with MPNet, following the
  paper's alignment recipe: match score = cosine similarity of step
  embeddings, standard Smith--Waterman recurrence with scalar gap penalty
  ``gamma``, and final score = mean similarity over the aligned pairs (0 if
  the alignment is empty);
* the paper leaves the gap penalty unspecified, so we compute the score for
  ``gamma`` in {0.25, 0.5, 1.0} with 0.5 as the primary setting.

Gold solutions come from the pinned OpenR1-Math-220k source dataset and are
joined by the same deterministic problem key used to build the trace pairs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


EXPERIMENT_ID = "tda_alignment"
RESULT_SCHEMA_VERSION = "1.0"
DATASET_ID = "Ki-Seki/ReasoningTracePairs"
DATASET_REVISION = "74408dea2b9f5adcafe6192ee6fa129a8c3bb617"
DATASET_CONFIG = "openr1-math"
SOURCE_DATASET = "open-r1/OpenR1-Math-220k"
SOURCE_REVISION = "e4e141ec9dea9f8326f4d347be56105859b2bd68"
SOURCE_SPLIT = "train"
EMBEDDING_MODEL_ID = "sentence-transformers/all-mpnet-base-v2"
EMBEDDING_MODEL_REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"
SEGMENTATION_VERSION = "paper_line_period_v1_with_reasoning_block_extraction"
RANDOM_SEED = 42
GAMMAS = (0.25, 0.5, 1.0)
PRIMARY_GAMMA = 0.5
GROUP_BATCH_SIZE = 8
EMBEDDING_BATCH_SIZE = 64
OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "experiment_outputs"
    / "exp_tda_alignment"
)
RESULT_PATH = OUTPUT_DIR / "results.jsonl"

_THINK_PATTERNS = (
    ("think_tag", re.compile(r"<think>\s*([\s\S]*?)\s*</think>", re.IGNORECASE)),
    (
        "think_bracket",
        re.compile(r"\[THINK\]\s*([\s\S]*?)\s*\[/THINK\]", re.IGNORECASE),
    ),
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=\.)\s+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the Smith-Waterman alignment objective on OpenR1."
    )
    parser.add_argument(
        "--max-groups",
        type=int,
        default=2_000,
        help="Maximum selected groups; zero processes the complete config.",
    )
    args = parser.parse_args()
    if args.max_groups < 0:
        parser.error("--max-groups must be zero or a positive integer")
    return args


def clean_text(value: Any) -> str:
    return str(value or "").strip()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def extract_reasoning_text(trace_text: str) -> tuple[str, str]:
    for mode, pattern in _THINK_PATTERNS:
        match = pattern.search(trace_text)
        if match:
            return match.group(1).strip(), mode
    return trace_text.strip(), "full_trace_fallback"


def extract_steps(reasoning_text: str) -> list[str]:
    text = reasoning_text
    for marker in (r"\(", r"\)", r"\[", r"\]", "$"):
        text = text.replace(marker, "")
    text = text.replace("\\", "").replace("<think>", "")
    steps: list[str] = []
    for line in text.splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        steps.extend(
            part.strip()
            for part in _SENTENCE_SPLIT_RE.split(cleaned)
            if part.strip()
        )
    return steps


def smith_waterman_alignment(
    similarity: np.ndarray, gamma: float
) -> dict[str, Any]:
    """Standard local alignment; score = mean similarity of aligned pairs."""
    rows, cols = similarity.shape
    height = np.zeros((rows + 1, cols + 1), dtype=np.float64)
    for u in range(1, rows + 1):
        previous = height[u - 1]
        current = height[u]
        for v in range(1, cols + 1):
            current[v] = max(
                0.0,
                previous[v - 1] + similarity[u - 1, v - 1],
                previous[v] - gamma,
                current[v - 1] - gamma,
            )
    best = np.unravel_index(int(np.argmax(height)), height.shape)
    aligned: list[tuple[int, int]] = []
    u, v = int(best[0]), int(best[1])
    while u > 0 and v > 0 and height[u, v] > 0.0:
        value = height[u, v]
        if value == height[u - 1, v - 1] + similarity[u - 1, v - 1]:
            aligned.append((u - 1, v - 1))
            u -= 1
            v -= 1
        elif value == height[u - 1, v] - gamma:
            u -= 1
        else:
            v -= 1
    aligned.reverse()
    if aligned:
        score = float(
            np.mean([similarity[i, j] for i, j in aligned])
        )
        coverage = len({j for _, j in aligned}) / cols
    else:
        score = 0.0
        coverage = 0.0
    return {
        "score": score,
        "aligned_pair_count": len(aligned),
        "gold_coverage": coverage,
        "peak_dp_value": float(height[best]),
    }


def package_versions() -> dict[str, str]:
    return {
        name: version(name)
        for name in ("datasets", "numpy", "sentence-transformers", "torch")
    }


def fixed_run_signature() -> dict[str, Any]:
    return {
        "experiment_id": EXPERIMENT_ID,
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "dataset_repo_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "dataset_config": DATASET_CONFIG,
        "source_dataset": SOURCE_DATASET,
        "source_revision": SOURCE_REVISION,
        "source_split": SOURCE_SPLIT,
        "gold_join_key": "source_field_plus_sha256_problem_prefix20",
        "embedding_model_id": EMBEDDING_MODEL_ID,
        "embedding_model_revision": EMBEDDING_MODEL_REVISION,
        "segmentation_version": SEGMENTATION_VERSION,
        "alignment": {
            "recurrence": "smith_waterman_local",
            "match_score": "cosine_similarity_of_step_embeddings",
            "gap_penalties": list(GAMMAS),
            "primary_gamma": PRIMARY_GAMMA,
            "score": "mean_similarity_over_aligned_pairs_zero_if_empty",
        },
        "random_seed": RANDOM_SEED,
        "package_versions": package_versions(),
    }


def load_gold_solutions() -> dict[str, str]:
    print(
        f"Loading {SOURCE_DATASET} revision={SOURCE_REVISION} "
        "columns=[problem, solution, source]",
        flush=True,
    )
    source = load_dataset(
        SOURCE_DATASET,
        split=SOURCE_SPLIT,
        revision=SOURCE_REVISION,
        columns=["problem", "solution", "source"],
    )
    gold: dict[str, str] = {}
    duplicates = 0
    for row in tqdm(source, desc="Indexing gold solutions", dynamic_ncols=True):
        problem_text = clean_text(row.get("problem"))
        solution = clean_text(row.get("solution"))
        origin = clean_text(row.get("source")) or "unknown"
        if not problem_text or not solution:
            continue
        problem_id = f"{origin}:{sha256_text(problem_text)[:20]}"
        if problem_id in gold:
            duplicates += 1
            continue
        gold[problem_id] = solution
    print(
        f"Indexed {len(gold):,} gold solutions ({duplicates:,} duplicate keys)",
        flush=True,
    )
    return gold


def read_existing_results(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    records: dict[str, dict[str, Any]] = {}
    expected = fixed_run_signature()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("run_signature") != expected:
                raise ValueError("Run signature mismatch in existing results")
            records[record["group_id"]] = record
    return records


def trace_payload(trace_text: str) -> dict[str, Any]:
    reasoning_text, extraction_mode = extract_reasoning_text(trace_text)
    steps = extract_steps(reasoning_text)
    return {
        "extraction_mode": extraction_mode,
        "step_count": len(steps),
        "steps": steps,
    }


def create_records(
    rows: list[dict[str, Any]],
    gold: dict[str, str],
    embedder: SentenceTransformer,
    device: str,
) -> list[dict[str, Any]]:
    started = time.perf_counter()
    prepared: list[dict[str, Any]] = []
    flat_steps: list[str] = []
    slices: list[dict[str, tuple[int, int]]] = []
    for row in rows:
        gold_text = gold.get(row["problem_id"])
        gold_steps = extract_steps(gold_text) if gold_text else []
        payload = {
            "gold_found": gold_text is not None,
            "gold_step_count": len(gold_steps),
            "positive": trace_payload(row["positive_traces"][0]["trace_text"]),
            "negative": trace_payload(row["negative_traces"][0]["trace_text"]),
        }
        row_slices: dict[str, tuple[int, int]] = {}
        for name, steps in (
            ("gold", gold_steps),
            ("positive", payload["positive"]["steps"]),
            ("negative", payload["negative"]["steps"]),
        ):
            start = len(flat_steps)
            flat_steps.extend(steps)
            row_slices[name] = (start, len(steps))
        prepared.append(payload)
        slices.append(row_slices)

    embeddings = (
        np.asarray(
            embedder.encode(
                flat_steps,
                batch_size=EMBEDDING_BATCH_SIZE,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        if flat_steps
        else np.zeros((0, 768), dtype=np.float32)
    )

    records: list[dict[str, Any]] = []
    signature = fixed_run_signature()
    for row, payload, row_slices in zip(rows, prepared, slices, strict=True):
        gold_start, gold_count = row_slices["gold"]
        gold_matrix = embeddings[gold_start : gold_start + gold_count]
        for side in ("positive", "negative"):
            start, count = row_slices[side]
            side_matrix = embeddings[start : start + count]
            alignments: dict[str, Any] = {}
            if count > 0 and gold_count > 0:
                similarity = side_matrix @ gold_matrix.T
                for gamma in GAMMAS:
                    alignments[f"gamma_{gamma}"] = smith_waterman_alignment(
                        similarity.astype(np.float64), gamma
                    )
            else:
                for gamma in GAMMAS:
                    alignments[f"gamma_{gamma}"] = None
            payload[side]["alignments"] = alignments
            payload[side].pop("steps")
        records.append(
            {
                "result_schema_version": RESULT_SCHEMA_VERSION,
                "experiment_id": EXPERIMENT_ID,
                "group_id": row["group_id"],
                "problem_id": row["problem_id"],
                "run_signature": signature,
                **payload,
                "runtime": {
                    "device": device,
                    "batch_wall_seconds": time.perf_counter() - started,
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                },
            }
        )
    return records


def main() -> None:
    args = parse_args()
    print(
        f"Loading {DATASET_ID} config={DATASET_CONFIG} revision={DATASET_REVISION}"
    )
    dataset = load_dataset(
        DATASET_ID,
        DATASET_CONFIG,
        split="train",
        revision=DATASET_REVISION,
    )
    count = len(dataset) if args.max_groups == 0 else min(args.max_groups, len(dataset))
    selected = dataset.shuffle(seed=RANDOM_SEED).select(range(count))
    selected_rows = [dict(row) for row in selected]
    print(f"Selected {len(selected_rows):,} of {len(dataset):,} groups")

    gold = load_gold_solutions()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    existing = read_existing_results(RESULT_PATH)
    pending = [
        row for row in selected_rows if row["group_id"] not in existing
    ]
    if not pending:
        print("All selected groups already have alignment results")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"Loading {EMBEDDING_MODEL_ID} revision={EMBEDDING_MODEL_REVISION} "
        f"on {device}"
    )
    embedder = SentenceTransformer(
        EMBEDDING_MODEL_ID,
        revision=EMBEDDING_MODEL_REVISION,
        device=device,
    )
    with RESULT_PATH.open("a", encoding="utf-8") as handle:
        progress = tqdm(
            total=len(pending),
            unit="group",
            desc="SW alignment",
            dynamic_ncols=True,
        )
        for start in range(0, len(pending), GROUP_BATCH_SIZE):
            batch = pending[start : start + GROUP_BATCH_SIZE]
            for record in create_records(batch, gold, embedder, device):
                handle.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                )
                handle.flush()
            progress.update(len(batch))
        progress.close()
    print(f"Wrote alignment results to {RESULT_PATH}")


if __name__ == "__main__":
    main()
