"""Mean-pooled step-embedding probe: a mid-cost content reference reader.

The simple baselines bound what surface statistics achieve, and the audited
structural methods bound specific structuralization choices, but neither says
how much correctness signal the trace *content* carries. This probe answers
that with the least structured content reader available inside the audit's
own pipeline: the official TDA segmentation and MPNet step embeddings
(byte-identical to ``exp_tda_trace_pairs/exp.py``), mean-pooled into one
vector per trace and read by a grouped out-of-fold logistic probe. Any gap
between this row and a structural method is attributable to the structural
mapping, not to missing content.
"""

from __future__ import annotations

import argparse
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
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


EXPERIMENT_ID = "embed_mean_trace_pairs"
RESULT_SCHEMA_VERSION = "1.0"
DATASET_ID = "Ki-Seki/ReasoningTracePairs"
DATASET_REVISION = "74408dea2b9f5adcafe6192ee6fa129a8c3bb617"
EMBEDDING_MODEL_ID = "sentence-transformers/all-mpnet-base-v2"
EMBEDDING_MODEL_REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"
SEGMENTATION_VERSION = "paper_line_period_v1_with_reasoning_block_extraction"
SUPPORTED_SUBSETS = (
    "openr1-math",
    "acemath-mixed",
    "opencode-reasoning2",
    "general-agentbench",
)
RANDOM_SEED = 42
GROUP_BATCH_SIZE = 8
EMBEDDING_BATCH_SIZE = 64
READER_NAME = "embed_mean"
OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "experiment_outputs"
    / "exp_embed_mean_trace_pairs"
)

_THINK_PATTERNS = (
    ("think_tag", re.compile(r"<think>\s*([\s\S]*?)\s*</think>", re.IGNORECASE)),
    (
        "think_bracket",
        re.compile(r"\[THINK\]\s*([\s\S]*?)\s*\[/THINK\]", re.IGNORECASE),
    ),
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=\.)\s+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the embed-mean probe.")
    parser.add_argument("--subset", required=True, choices=SUPPORTED_SUBSETS)
    parser.add_argument(
        "--max-groups",
        type=int,
        default=0,
        help="Maximum selected groups; zero processes the complete config.",
    )
    args = parser.parse_args()
    if args.max_groups < 0:
        parser.error("--max-groups must be zero or a positive integer")
    return args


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


def package_versions() -> dict[str, str]:
    return {
        name: version(name)
        for name in ("datasets", "numpy", "scikit-learn", "sentence-transformers", "torch")
    }


def fixed_run_signature(subset: str) -> dict[str, Any]:
    return {
        "experiment_id": EXPERIMENT_ID,
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "dataset_repo_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "dataset_config": subset,
        "embedding_model_id": EMBEDDING_MODEL_ID,
        "embedding_model_revision": EMBEDDING_MODEL_REVISION,
        "segmentation_version": SEGMENTATION_VERSION,
        "trace_vector": "unweighted_mean_of_normalized_step_embeddings",
        "reader": (
            "standard_scaler_plus_logistic_regression_liblinear_seed_42"
        ),
        "random_seed": RANDOM_SEED,
        "package_versions": package_versions(),
    }


def trace_vector(
    steps: list[str], embedder: SentenceTransformer
) -> np.ndarray | None:
    if not steps:
        return None
    embeddings = embedder.encode(
        steps,
        batch_size=EMBEDDING_BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(embeddings, dtype=np.float32).mean(axis=0)


def main() -> None:
    args = parse_args()
    print(
        f"Loading {DATASET_ID} config={args.subset} revision={DATASET_REVISION}"
    )
    dataset = load_dataset(
        DATASET_ID,
        args.subset,
        split="train",
        revision=DATASET_REVISION,
    )
    count = (
        len(dataset) if args.max_groups == 0 else min(args.max_groups, len(dataset))
    )
    selected = dataset.shuffle(seed=RANDOM_SEED).select(range(count))
    rows = [dict(row) for row in selected]
    print(f"Selected {len(rows):,} of {len(dataset):,} groups")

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

    vectors: list[dict[str, Any]] = []
    for row in tqdm(rows, desc=args.subset, unit="group", dynamic_ncols=True):
        entry: dict[str, Any] = {
            "group_id": row["group_id"],
            "problem_id": row["problem_id"],
        }
        for side in ("positive", "negative"):
            trace_text = row[f"{side}_traces"][0]["trace_text"]
            reasoning_text, extraction_mode = extract_reasoning_text(trace_text)
            steps = extract_steps(reasoning_text)
            vector = trace_vector(steps, embedder)
            entry[side] = {
                "extraction_mode": extraction_mode,
                "step_count": len(steps),
                "status": "ok" if vector is not None else "empty_trace",
                "vector": vector,
            }
        vectors.append(entry)

    valid = [
        entry
        for entry in vectors
        if entry["positive"]["status"] == "ok"
        and entry["negative"]["status"] == "ok"
    ]
    print(f"{len(valid):,} of {len(vectors):,} pairs are valid")
    features = np.stack(
        [entry[side]["vector"] for entry in valid for side in ("positive", "negative")]
    )
    labels = np.asarray(
        [label for _ in valid for label in (1, 0)], dtype=np.int64
    )
    groups = np.asarray(
        [entry["problem_id"] for entry in valid for _ in range(2)], dtype=object
    )
    splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_SEED
    )
    scores = np.full(len(labels), np.nan, dtype=np.float64)
    fold_ids = np.full(len(labels), -1, dtype=np.int64)
    for fold, (train_index, test_index) in enumerate(
        splitter.split(features, labels, groups=groups)
    ):
        if set(groups[train_index]) & set(groups[test_index]):
            raise AssertionError("problem_id leaked across OOF folds")
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=5000, solver="liblinear", random_state=RANDOM_SEED
            ),
        )
        model.fit(features[train_index], labels[train_index])
        scores[test_index] = model.predict_proba(features[test_index])[:, 1]
        fold_ids[test_index] = fold
    if not np.isfinite(scores).all():
        raise AssertionError("OOF scores are incomplete")

    signature = fixed_run_signature(args.subset)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_path = OUTPUT_DIR / f"results_{args.subset}.jsonl"
    valid_ids = {entry["group_id"]: index for index, entry in enumerate(valid)}
    with result_path.open("w", encoding="utf-8") as handle:
        for entry in vectors:
            index = valid_ids.get(entry["group_id"])
            record: dict[str, Any] = {
                "result_schema_version": RESULT_SCHEMA_VERSION,
                "experiment_id": EXPERIMENT_ID,
                "dataset": {
                    "repo_id": DATASET_ID,
                    "revision": DATASET_REVISION,
                    "config": args.subset,
                    "group_id": entry["group_id"],
                    "problem_id": entry["problem_id"],
                },
                "run_signature": signature,
                "positive": {
                    "extraction_mode": entry["positive"]["extraction_mode"],
                    "step_count": entry["positive"]["step_count"],
                    "status": entry["positive"]["status"],
                },
                "negative": {
                    "extraction_mode": entry["negative"]["extraction_mode"],
                    "step_count": entry["negative"]["step_count"],
                    "status": entry["negative"]["status"],
                },
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            if index is None:
                record["cv"] = {"eligible": False, "fold": None}
                record["readers"] = {READER_NAME: None}
            else:
                positive_score = float(scores[2 * index])
                negative_score = float(scores[2 * index + 1])
                record["cv"] = {
                    "eligible": True,
                    "strategy": "StratifiedGroupKFold",
                    "group_key": "problem_id",
                    "n_splits": 5,
                    "fold": int(fold_ids[2 * index]),
                }
                record["readers"] = {
                    READER_NAME: {
                        "positive_score": positive_score,
                        "negative_score": negative_score,
                        "difference": positive_score - negative_score,
                    }
                }
            handle.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
    print(f"Wrote {len(vectors):,} OOF result groups to {result_path}")


if __name__ == "__main__":
    main()
