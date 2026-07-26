"""Extract TDA features and produce grouped OOF OLS scores."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import re
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from datasets import Dataset, load_dataset
from scipy.stats import skew
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


EXPERIMENT_ID = "tda_trace_pairs"
RESULT_SCHEMA_VERSION = "1.0"
DATASET_ID = "Ki-Seki/ReasoningTracePairs"
DATASET_REVISION = "74408dea2b9f5adcafe6192ee6fa129a8c3bb617"
EMBEDDING_MODEL_ID = "sentence-transformers/all-mpnet-base-v2"
EMBEDDING_MODEL_REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"
SUPPORTED_SUBSETS = (
    "openr1-math",
    "acemath-mixed",
    "opencode-reasoning2",
    "general-agentbench",
)
RANDOM_SEED = 42
GRID_SIZE = 128
GROUP_BATCH_SIZE = 4
MAX_TDA_WORKERS = 8
MIN_SHARED_FREE_BYTES = 2 * 1024**3
MEMORY_ESTIMATE_MULTIPLIER = 24
MEMORY_BUDGET_FRACTION = 0.60
SINGLE_TASK_LIMIT_FRACTION = 0.70
SEGMENTATION_VERSION = "paper_line_period_v1_with_reasoning_block_extraction"
DATASET_SNAPSHOT_ENV = "REASONING_TRACE_PAIRS_SNAPSHOT"
OUTPUT_DIR = Path(
    os.environ.get(
        "TDA_TRACE_PAIRS_OUTPUT_DIR",
        str(
            Path(__file__).resolve().parents[1]
            / "experiment_outputs"
            / "exp_tda_trace_pairs"
        ),
    )
)
TEMP_ROOT = (
    Path(os.environ.get("TDA_TEMP_ROOT", Path.home() / "trace-structure-tmp"))
    / "exp_tda_trace_pairs"
)

H0_FEATURES = (
    "h0_count",
    "h0_total_life",
    "h0_max_life",
    "h0_mean_life",
    "h0_entropy",
    "h0_skewness",
    "h0_betti_width",
    "h0_betti_centroid",
    "h0_betti_spread",
    "h0_landscape_mean",
    "h0_landscape_max",
    "h0_landscape_area",
)
H1_FEATURES = (
    "h1_count",
    "h1_total_life",
    "h1_max_life",
    "h1_mean_life",
    "h1_entropy",
    "h1_skewness",
    "h1_max_birth",
    "h1_max_death",
    "h1_betti_peak",
    "h1_betti_location",
    "h1_betti_width",
    "h1_betti_centroid",
    "h1_betti_spread",
    "h1_landscape_mean",
    "h1_landscape_max",
    "h1_landscape_area",
)
TDA_FEATURES = H0_FEATURES + H1_FEATURES
LENGTH_FEATURES = (
    "reasoning_chars",
    "reasoning_words",
    "step_count",
    "avg_step_chars",
)
FORMAT_FEATURES = (
    "final_cue_position",
    "boxed_position",
    "word_entropy",
    "unique_word_ratio",
    "trigram_repeat_ratio",
)
READER_FEATURES = {
    "length4": ("length4", LENGTH_FEATURES),
    "format5": ("format5", FORMAT_FEATURES),
    "tda28": ("tda28", TDA_FEATURES),
    "tda28_plus_format5": (
        "combined",
        tuple(f"tda28.{name}" for name in TDA_FEATURES)
        + tuple(f"format5.{name}" for name in FORMAT_FEATURES),
    ),
}

_THINK_PATTERNS = (
    ("think_tag", re.compile(r"<think>\s*([\s\S]*?)\s*</think>", re.IGNORECASE)),
    (
        "think_bracket",
        re.compile(r"\[THINK\]\s*([\s\S]*?)\s*\[/THINK\]", re.IGNORECASE),
    ),
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=\.)\s+")
_WORD_RE = re.compile(r"[A-Za-z]+|\d+|\\[A-Za-z]+")
_FINAL_RE = re.compile(
    r"final answer|the answer is|therefore,? the answer|\u7b54\u6848\u662f|\u6700\u7ec8\u7b54\u6848",
    re.IGNORECASE,
)
_BOXED_RE = re.compile(r"\\boxed\s*\{")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract TDA features and grouped OOF OLS scores."
    )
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


def token_words(text: str) -> list[str]:
    return [token.lower() for token in _WORD_RE.findall(text)]


def discrete_entropy(items: list[str]) -> float:
    if not items:
        return 0.0
    counts = Counter(items)
    total = len(items)
    return float(
        -sum((count / total) * math.log(count / total) for count in counts.values())
    )


def trigram_repeat_ratio(words: list[str]) -> float:
    if len(words) < 3:
        return 0.0
    trigrams = [tuple(words[index : index + 3]) for index in range(len(words) - 2)]
    return float(1.0 - len(set(trigrams)) / len(trigrams))


def format_features(trace_text: str) -> dict[str, float]:
    words = token_words(trace_text)
    final_positions = [match.start() for match in _FINAL_RE.finditer(trace_text)]
    boxed_positions = [match.start() for match in _BOXED_RE.finditer(trace_text)]
    char_count = max(1, len(trace_text))
    return {
        "final_cue_position": (
            float(max(final_positions) / char_count) if final_positions else -1.0
        ),
        "boxed_position": (
            float(max(boxed_positions) / char_count) if boxed_positions else -1.0
        ),
        "word_entropy": discrete_entropy(words),
        "unique_word_ratio": float(len(set(words)) / max(1, len(words))),
        "trigram_repeat_ratio": trigram_repeat_ratio(words),
    }


def length_features(reasoning_text: str, steps: list[str]) -> dict[str, float]:
    chars = len(reasoning_text)
    return {
        "reasoning_chars": float(chars),
        "reasoning_words": float(len(token_words(reasoning_text))),
        "step_count": float(len(steps)),
        "avg_step_chars": float(chars / max(1, len(steps))),
    }


def available_memory_bytes() -> int:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    page_size = os.sysconf("SC_PAGE_SIZE")
    available_pages = os.sysconf("SC_AVPHYS_PAGES")
    return int(page_size * available_pages)


def estimated_tda_memory_bytes(step_count: int) -> int:
    return MEMORY_ESTIMATE_MULTIPLIER * step_count * step_count


def finite_intervals(diagram: np.ndarray) -> np.ndarray:
    if diagram.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(diagram[np.isfinite(diagram).all(axis=1)], dtype=np.float64)


def interval_entropy(lifetimes: np.ndarray) -> float:
    positive = lifetimes[lifetimes > 0]
    if positive.size == 0:
        return 0.0
    probabilities = positive / positive.sum()
    return float(-np.sum(probabilities * np.log(probabilities)))


def lifetime_skewness(lifetimes: np.ndarray) -> float:
    if lifetimes.size < 3 or np.allclose(lifetimes, lifetimes[0]):
        return 0.0
    value = float(skew(lifetimes, bias=False))
    return value if math.isfinite(value) else 0.0


def diagram_features(intervals: np.ndarray, prefix: str) -> dict[str, float]:
    if intervals.size == 0:
        return {
            f"{prefix}_count": 0.0,
            f"{prefix}_total_life": 0.0,
            f"{prefix}_max_life": 0.0,
            f"{prefix}_mean_life": 0.0,
            f"{prefix}_entropy": 0.0,
            f"{prefix}_skewness": 0.0,
            f"{prefix}_max_birth": 0.0,
            f"{prefix}_max_death": 0.0,
        }
    lifetimes = intervals[:, 1] - intervals[:, 0]
    return {
        f"{prefix}_count": float(len(intervals)),
        f"{prefix}_total_life": float(lifetimes.sum()),
        f"{prefix}_max_life": float(lifetimes.max()),
        f"{prefix}_mean_life": float(lifetimes.mean()),
        f"{prefix}_entropy": interval_entropy(lifetimes),
        f"{prefix}_skewness": lifetime_skewness(lifetimes),
        f"{prefix}_max_birth": float(intervals[:, 0].max()),
        f"{prefix}_max_death": float(intervals[:, 1].max()),
    }


def betti_features(
    intervals: np.ndarray, prefix: str, grid: np.ndarray
) -> dict[str, float]:
    keys = ("peak", "location", "width", "centroid", "spread")
    if intervals.size == 0 or grid.size == 0:
        return {f"{prefix}_betti_{key}": 0.0 for key in keys}
    alive = (
        (intervals[:, 0, None] <= grid[None, :])
        & (grid[None, :] < intervals[:, 1, None])
    ).sum(axis=0, dtype=np.float64)
    peak = float(alive.max())
    location = float(grid[int(alive.argmax())]) if peak > 0 else 0.0
    mass = float(alive.sum())
    if mass == 0.0:
        width = centroid = spread = 0.0
    else:
        weights = alive / mass
        centroid = float(np.sum(weights * grid))
        spread = float(np.sqrt(np.sum(weights * (grid - centroid) ** 2)))
        nonzero = grid[alive > 0]
        width = float(nonzero[-1] - nonzero[0]) if nonzero.size else 0.0
    return {
        f"{prefix}_betti_peak": peak,
        f"{prefix}_betti_location": location,
        f"{prefix}_betti_width": width,
        f"{prefix}_betti_centroid": centroid,
        f"{prefix}_betti_spread": spread,
    }


def landscape_features(
    intervals: np.ndarray, prefix: str, grid: np.ndarray
) -> dict[str, float]:
    if intervals.size == 0 or grid.size == 0:
        return {
            f"{prefix}_landscape_mean": 0.0,
            f"{prefix}_landscape_max": 0.0,
            f"{prefix}_landscape_area": 0.0,
        }
    births = intervals[:, 0, None]
    deaths = intervals[:, 1, None]
    values = np.maximum(
        0.0,
        np.minimum(grid[None, :] - births, deaths - grid[None, :]),
    )
    landscape = values.max(axis=0)
    return {
        f"{prefix}_landscape_mean": float(landscape.mean()),
        f"{prefix}_landscape_max": float(landscape.max()),
        f"{prefix}_landscape_area": float(np.trapezoid(landscape, grid)),
    }


def json_diagram(diagram: np.ndarray) -> list[list[float | None]]:
    return [
        [float(birth), float(death) if math.isfinite(float(death)) else None]
        for birth, death in diagram
    ]


def compute_tda(embeddings: np.ndarray) -> dict[str, Any]:
    from ripser import ripser

    started = time.perf_counter()
    step_count = int(len(embeddings))
    available = available_memory_bytes()
    estimated = estimated_tda_memory_bytes(step_count)
    if estimated > available * SINGLE_TASK_LIMIT_FRACTION:
        raise MemoryError(
            f"Exact TDA for {step_count} steps estimates {estimated:,} bytes, "
            f"exceeding 70% of {available:,} available bytes"
        )
    distance = np.asarray(1.0 - embeddings @ embeddings.T, dtype=np.float32)
    np.clip(distance, 0.0, 2.0, out=distance)
    np.fill_diagonal(distance, 0.0)
    upper = distance[np.triu_indices(step_count, k=1)]
    diagrams = ripser(distance, distance_matrix=True, maxdim=1)["dgms"]
    raw_h0 = np.asarray(diagrams[0], dtype=np.float64)
    raw_h1 = (
        np.asarray(diagrams[1], dtype=np.float64)
        if len(diagrams) > 1
        else np.zeros((0, 2), dtype=np.float64)
    )
    h0 = finite_intervals(raw_h0)
    h1 = finite_intervals(raw_h1)
    max_death = max(
        [1e-6]
        + ([float(h0[:, 1].max())] if h0.size else [])
        + ([float(h1[:, 1].max())] if h1.size else [])
    )
    grid = np.linspace(0.0, max_death, GRID_SIZE, dtype=np.float64)
    all_features: dict[str, float] = {}
    for prefix, intervals in (("h0", h0), ("h1", h1)):
        all_features.update(diagram_features(intervals, prefix))
        all_features.update(betti_features(intervals, prefix, grid))
        all_features.update(landscape_features(intervals, prefix, grid))
    features = {name: float(all_features[name]) for name in TDA_FEATURES}
    if set(features) != set(TDA_FEATURES) or not all(
        math.isfinite(value) for value in features.values()
    ):
        raise AssertionError("TDA feature vector is incomplete or non-finite")
    return {
        "persistence_diagrams": {
            "h0": json_diagram(raw_h0),
            "h1": json_diagram(raw_h1),
        },
        "tda28": features,
        "tda_diagnostics": {
            "step_count": step_count,
            "estimated_peak_memory_bytes": estimated,
            "h0_total_interval_count": int(len(raw_h0)),
            "h0_finite_death_count": int(len(h0)),
            "h1_total_interval_count": int(len(raw_h1)),
            "h1_finite_interval_count": int(len(h1)),
            "distance_mean": float(upper.mean()) if upper.size else 0.0,
            "distance_std": float(upper.std()) if upper.size else 0.0,
        },
        "tda_seconds": time.perf_counter() - started,
    }


def prepare_trace(trace: dict[str, str]) -> dict[str, Any]:
    trace_text = trace["trace_text"]
    reasoning_text, extraction_mode = extract_reasoning_text(trace_text)
    steps = extract_steps(reasoning_text)
    return {
        "trace_id": trace["trace_id"],
        "extraction_mode": extraction_mode,
        "status": "ok" if len(steps) >= 2 else "insufficient_steps",
        "full_trace_chars": len(trace_text),
        "reasoning_chars": len(reasoning_text),
        "steps": steps,
        "length4": length_features(reasoning_text, steps),
        "format5": format_features(trace_text),
    }


def encode_with_oom_fallback(
    embedder: SentenceTransformer, steps: list[str]
) -> tuple[np.ndarray, int, float]:
    started = time.perf_counter()
    last_error: Exception | None = None
    for batch_size in (64, 32, 16, 8, 4, 2, 1):
        try:
            embeddings = embedder.encode(
                steps,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return (
                np.asarray(embeddings, dtype=np.float32),
                batch_size,
                time.perf_counter() - started,
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
            if "out of memory" not in str(error).lower():
                raise
            last_error = error
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"CUDA OOM at embedding batch size {batch_size}; retrying")
    raise RuntimeError("Embedding failed at batch size 1") from last_error


def run_tda_waves(
    executor: ProcessPoolExecutor,
    tasks: list[tuple[int, np.ndarray]],
) -> dict[int, dict[str, Any]]:
    remaining = sorted(
        tasks,
        key=lambda item: estimated_tda_memory_bytes(len(item[1])),
        reverse=True,
    )
    results: dict[int, dict[str, Any]] = {}
    while remaining:
        available = available_memory_bytes()
        budget = int(available * MEMORY_BUDGET_FRACTION)
        wave: list[tuple[int, np.ndarray]] = []
        used = 0
        deferred: list[tuple[int, np.ndarray]] = []
        for task in remaining:
            required = estimated_tda_memory_bytes(len(task[1]))
            if required > available * SINGLE_TASK_LIMIT_FRACTION:
                raise MemoryError(
                    f"Exact TDA for {len(task[1])} steps exceeds the current memory limit"
                )
            if len(wave) < MAX_TDA_WORKERS and (not wave or used + required <= budget):
                wave.append(task)
                used += required
            else:
                deferred.append(task)
        futures = {executor.submit(compute_tda, array): index for index, array in wave}
        for future, index in ((future, futures[future]) for future in futures):
            results[index] = future.result()
        remaining = deferred
    return results


def create_feature_records(
    rows: list[dict[str, Any]],
    subset: str,
    embedder: SentenceTransformer,
    executor: ProcessPoolExecutor,
    device: str,
) -> list[dict[str, Any]]:
    batch_started = time.perf_counter()
    prepared = [
        prepare_trace(trace)
        for row in rows
        for trace in (row["positive_traces"][0], row["negative_traces"][0])
    ]
    valid_indices = [
        index for index, trace in enumerate(prepared) if trace["status"] == "ok"
    ]
    flat_steps = [step for index in valid_indices for step in prepared[index]["steps"]]
    embedding_batch_size = None
    embedding_seconds = 0.0
    embeddings_by_index: dict[int, np.ndarray] = {}
    if flat_steps:
        all_embeddings, embedding_batch_size, embedding_seconds = encode_with_oom_fallback(
            embedder, flat_steps
        )
        cursor = 0
        for index in valid_indices:
            count = len(prepared[index]["steps"])
            embeddings_by_index[index] = all_embeddings[cursor : cursor + count]
            cursor += count
        if cursor != len(all_embeddings):
            raise AssertionError("Embedding slices do not cover the encoded steps")
    tda_results = run_tda_waves(
        executor,
        [(index, embeddings_by_index[index]) for index in valid_indices],
    )
    for index, trace in enumerate(prepared):
        if trace["status"] == "ok":
            trace.update(tda_results[index])
        else:
            trace.update(
                {
                    "persistence_diagrams": {"h0": [], "h1": []},
                    "tda28": None,
                    "tda_diagnostics": None,
                    "tda_seconds": 0.0,
                }
            )
        step_fraction = len(trace["steps"]) / max(1, len(flat_steps))
        trace["embedding_seconds"] = embedding_seconds * step_fraction
    signature = fixed_run_signature(subset)
    records: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        records.append(
            {
                "result_schema_version": RESULT_SCHEMA_VERSION,
                "experiment_id": EXPERIMENT_ID,
                "dataset": {
                    "repo_id": DATASET_ID,
                    "revision": DATASET_REVISION,
                    "config": subset,
                    "source_schema_version": row["schema_version"],
                    "group_id": row["group_id"],
                    "dataset_id": row["dataset_id"],
                    "source_subset": row["subset"],
                    "split": row["split"],
                    "problem_id": row["problem_id"],
                    "problem_text": row["problem_text"],
                    "model_id": row["model_id"],
                },
                "run_signature": signature,
                "positive": prepared[2 * row_index],
                "negative": prepared[2 * row_index + 1],
                "runtime": {
                    "device": device,
                    "embedding_batch_size_used": embedding_batch_size,
                    "batch_wall_seconds": time.perf_counter() - batch_started,
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                },
            }
        )
    return records


def validate_dataset_row(row: dict[str, Any]) -> None:
    required = {
        "schema_version",
        "group_id",
        "dataset_id",
        "subset",
        "split",
        "problem_id",
        "problem_text",
        "model_id",
        "positive_traces",
        "negative_traces",
    }
    missing = sorted(required - set(row))
    if missing:
        raise ValueError(f"Dataset row is missing fields: {missing}")
    if row["schema_version"] != "1.0":
        raise ValueError(f"Unsupported dataset schema: {row['schema_version']}")
    if len(row["positive_traces"]) != 1 or len(row["negative_traces"]) != 1:
        raise ValueError(
            f"Group {row['group_id']} must contain exactly one positive and one negative trace"
        )
    for field in ("positive_traces", "negative_traces"):
        if set(row[field][0]) != {"trace_id", "trace_text"}:
            raise ValueError(f"Unexpected trace fields in group {row['group_id']}")


def select_groups(dataset: Dataset, max_groups: int) -> Dataset:
    count = len(dataset) if max_groups == 0 else min(max_groups, len(dataset))
    return dataset.shuffle(seed=RANDOM_SEED).select(range(count))


def package_versions() -> dict[str, str]:
    return {
        name: version(name)
        for name in (
            "numpy",
            "ripser",
            "scikit-learn",
            "sentence-transformers",
            "torch",
        )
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
        "grid_size": GRID_SIZE,
        "random_seed": RANDOM_SEED,
        "tda_features": list(TDA_FEATURES),
        "length_features": list(LENGTH_FEATURES),
        "format_features": list(FORMAT_FEATURES),
        "readers": list(READER_FEATURES),
        "package_versions": package_versions(),
        **(
            {"dataset_snapshot": str(Path(snapshot).expanduser().resolve())}
            if (snapshot := os.environ.get(DATASET_SNAPSHOT_ENV))
            else {}
        ),
    }


def iter_jsonl_tolerate_partial_tail(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
    with path.open("rb") as handle:
        while True:
            line_start = handle.tell()
            raw = handle.readline()
            if not raw:
                break
            if not raw.strip():
                continue
            try:
                yield json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                if handle.read().strip():
                    raise ValueError(f"Malformed non-final JSONL row in {path}") from error
                print(f"Ignored a partial trailing row at byte {line_start} in {path}")
                break


def feature_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in record.items()
        if key not in {"cv", "readers"}
    }


def load_reusable_records(
    checkpoint_path: Path,
    final_path: Path,
    subset: str,
    target_ids: set[str],
) -> dict[str, dict[str, Any]]:
    expected = fixed_run_signature(subset)
    records: dict[str, dict[str, Any]] = {}
    for path in (final_path, checkpoint_path):
        for raw in iter_jsonl_tolerate_partial_tail(path):
            record = feature_record(raw)
            group_id = record.get("dataset", {}).get("group_id")
            if not group_id:
                raise ValueError(f"Missing group_id in {path}")
            if group_id not in target_ids:
                raise ValueError(
                    f"Existing group {group_id} is outside the requested deterministic sample"
                )
            if record.get("run_signature") != expected:
                raise ValueError(f"Run signature mismatch for existing group {group_id}")
            records[group_id] = record
    return records


def write_jsonl_line(handle: Any, record: dict[str, Any]) -> None:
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


def feature_vector(trace: dict[str, Any], reader: str) -> list[float]:
    if reader == "length4":
        return [float(trace["length4"][name]) for name in LENGTH_FEATURES]
    if reader == "format5":
        return [float(trace["format5"][name]) for name in FORMAT_FEATURES]
    if reader == "tda28":
        return [float(trace["tda28"][name]) for name in TDA_FEATURES]
    if reader == "tda28_plus_format5":
        return feature_vector(trace, "tda28") + feature_vector(trace, "format5")
    raise KeyError(reader)


def add_grouped_oof(records: list[dict[str, Any]]) -> None:
    valid = [
        record
        for record in records
        if record["positive"]["status"] == "ok"
        and record["negative"]["status"] == "ok"
    ]
    for record in records:
        if not (
            record["positive"]["status"] == "ok"
            and record["negative"]["status"] == "ok"
        ):
            reasons = [
                f"{side}_{record[side]['status']}"
                for side in ("positive", "negative")
                if record[side]["status"] != "ok"
            ]
            record["cv"] = {
                "eligible": False,
                "strategy": "StratifiedGroupKFold",
                "group_key": "problem_id",
                "fold": None,
                "exclusion_reasons": reasons,
            }
            record["readers"] = {reader: None for reader in READER_FEATURES}
    if not valid:
        raise ValueError("No pairs contain valid TDA features on both sides")
    problem_ids = np.asarray(
        [record["dataset"]["problem_id"] for record in valid for _ in range(2)],
        dtype=object,
    )
    labels = np.asarray([label for _ in valid for label in (1, 0)], dtype=np.int64)
    unique_problems = np.unique(problem_ids)
    n_splits = min(5, len(unique_problems))
    if n_splits < 2:
        raise ValueError("At least two unique problem_id values are required for OOF")
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    dummy = np.zeros((len(labels), 1), dtype=np.float64)
    fold_ids = np.full(len(labels), -1, dtype=np.int64)
    for fold, (train_index, test_index) in enumerate(
        splitter.split(dummy, labels, groups=problem_ids)
    ):
        if set(problem_ids[train_index]) & set(problem_ids[test_index]):
            raise AssertionError("problem_id leaked across OOF train and test folds")
        fold_ids[test_index] = fold
    if np.any(fold_ids < 0):
        raise AssertionError("OOF fold assignment is incomplete")
    scores_by_reader: dict[str, np.ndarray] = {}
    for reader in READER_FEATURES:
        matrix = np.asarray(
            [
                feature_vector(record[side], reader)
                for record in valid
                for side in ("positive", "negative")
            ],
            dtype=np.float64,
        )
        if not np.isfinite(matrix).all():
            raise AssertionError(f"Reader {reader} contains non-finite features")
        scores = np.full(len(labels), np.nan, dtype=np.float64)
        for fold in range(n_splits):
            test_index = np.flatnonzero(fold_ids == fold)
            train_index = np.flatnonzero(fold_ids != fold)
            model = make_pipeline(StandardScaler(), LinearRegression())
            model.fit(matrix[train_index], labels[train_index])
            scores[test_index] = model.predict(matrix[test_index])
        if not np.isfinite(scores).all():
            raise AssertionError(f"Reader {reader} produced non-finite OOF scores")
        scores_by_reader[reader] = scores
    problem_fold: dict[str, int] = {}
    for problem_id, fold in zip(problem_ids, fold_ids):
        previous = problem_fold.setdefault(str(problem_id), int(fold))
        if previous != int(fold):
            raise AssertionError("One problem_id was assigned to multiple folds")
    for index, record in enumerate(valid):
        fold = int(fold_ids[2 * index])
        if fold != int(fold_ids[2 * index + 1]):
            raise AssertionError("Positive and negative traces are in different folds")
        record["cv"] = {
            "eligible": True,
            "strategy": "StratifiedGroupKFold",
            "group_key": "problem_id",
            "n_splits": n_splits,
            "fold": fold,
            "exclusion_reasons": [],
        }
        record["readers"] = {}
        for reader, scores in scores_by_reader.items():
            positive_score = float(scores[2 * index])
            negative_score = float(scores[2 * index + 1])
            record["readers"][reader] = {
                "positive_score": positive_score,
                "negative_score": negative_score,
                "difference": positive_score - negative_score,
            }


def validate_final_records(records: list[dict[str, Any]], expected_count: int) -> None:
    if len(records) != expected_count:
        raise AssertionError("Final result count does not match the selected groups")
    group_ids = [record["dataset"]["group_id"] for record in records]
    if len(group_ids) != len(set(group_ids)):
        raise AssertionError("Final results contain duplicate group_id values")
    problem_folds: dict[str, int] = {}
    for record in records:
        if not record["cv"]["eligible"]:
            continue
        fold = int(record["cv"]["fold"])
        problem_id = record["dataset"]["problem_id"]
        previous = problem_folds.setdefault(problem_id, fold)
        if previous != fold:
            raise AssertionError("A problem_id appears in multiple folds")
        for reader in READER_FEATURES:
            values = record["readers"][reader]
            if values is None or not all(math.isfinite(float(value)) for value in values.values()):
                raise AssertionError(f"Missing OOF result for reader {reader}")


def publish_results(records: list[dict[str, Any]], local_path: Path, final_path: Path) -> None:
    with local_path.open("w", encoding="utf-8") as handle:
        for record in records:
            write_jsonl_line(handle, record)
        os.fsync(handle.fileno())
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    required = local_path.stat().st_size + MIN_SHARED_FREE_BYTES
    free = shutil.disk_usage(OUTPUT_DIR).free
    if free < required:
        raise OSError(
            f"Shared output needs {required:,} free bytes but only {free:,} are available"
        )
    temporary = final_path.with_suffix(final_path.suffix + ".tmp")
    with local_path.open("rb") as source, temporary.open("wb") as target:
        shutil.copyfileobj(source, target, length=16 * 1024**2)
        target.flush()
        os.fsync(target.fileno())
    os.replace(temporary, final_path)


def main() -> None:
    args = parse_args()
    snapshot_value = os.environ.get(DATASET_SNAPSHOT_ENV)
    if snapshot_value:
        snapshot = Path(snapshot_value).expanduser().resolve()
        data_files = sorted((snapshot / args.subset).glob("*.parquet"))
        if not data_files:
            raise FileNotFoundError(
                f"No Parquet files found for {args.subset} under {snapshot}"
            )
        print(f"Using {len(data_files)} local Parquet file(s) from {snapshot}")
        dataset = load_dataset(
            "parquet",
            data_files={"train": [str(p) for p in data_files]},
            split="train",
        )
    else:
        print(
            f"Loading {DATASET_ID} config={args.subset} revision={DATASET_REVISION}"
        )
        dataset = load_dataset(
            DATASET_ID,
            args.subset,
            split="train",
            revision=DATASET_REVISION,
        )
    selected = select_groups(dataset, args.max_groups)
    selected_rows = [dict(row) for row in selected]
    for row in selected_rows:
        validate_dataset_row(row)
    selected_ids = [row["group_id"] for row in selected_rows]
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError("The selected dataset contains duplicate group_id values")
    print(f"Selected {len(selected_rows):,} of {len(dataset):,} groups")

    temp_dir = TEMP_ROOT / args.subset
    temp_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = temp_dir / f"features_{args.subset}.jsonl"
    local_result_path = temp_dir / f"results_{args.subset}.jsonl"
    final_path = OUTPUT_DIR / f"results_{args.subset}.jsonl"
    reusable = load_reusable_records(
        checkpoint_path,
        final_path,
        args.subset,
        set(selected_ids),
    )
    pending_rows = [row for row in selected_rows if row["group_id"] not in reusable]

    if pending_rows:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(
            f"Loading {EMBEDDING_MODEL_ID} revision={EMBEDDING_MODEL_REVISION} on {device}"
        )
        embedder = SentenceTransformer(
            EMBEDDING_MODEL_ID,
            revision=EMBEDDING_MODEL_REVISION,
            device=device,
        )
        context = multiprocessing.get_context("spawn")
        with checkpoint_path.open("w", encoding="utf-8") as handle:
            for group_id in selected_ids:
                if group_id in reusable:
                    write_jsonl_line(handle, reusable[group_id])
            with ProcessPoolExecutor(
                max_workers=MAX_TDA_WORKERS,
                mp_context=context,
            ) as executor:
                progress = tqdm(
                    total=len(pending_rows),
                    unit="group",
                    dynamic_ncols=True,
                    desc=args.subset,
                )
                for start in range(0, len(pending_rows), GROUP_BATCH_SIZE):
                    batch = pending_rows[start : start + GROUP_BATCH_SIZE]
                    records = create_feature_records(
                        batch,
                        args.subset,
                        embedder,
                        executor,
                        device,
                    )
                    for record in records:
                        reusable[record["dataset"]["group_id"]] = record
                        write_jsonl_line(handle, record)
                    progress.set_postfix(
                        largest_step_count=max(
                            len(record[side]["steps"])
                            for record in records
                            for side in ("positive", "negative")
                        ),
                        refresh=False,
                    )
                    progress.update(len(records))
                progress.close()
    else:
        print("All selected feature records are reusable; skipping embedding and TDA")

    records = [feature_record(reusable[group_id]) for group_id in selected_ids]
    add_grouped_oof(records)
    validate_final_records(records, len(selected_rows))
    publish_results(records, local_result_path, final_path)
    checkpoint_path.unlink(missing_ok=True)
    local_result_path.unlink(missing_ok=True)
    try:
        temp_dir.rmdir()
    except OSError:
        pass
    print(f"Wrote {len(records):,} OOF result groups to {final_path}")


if __name__ == "__main__":
    main()
