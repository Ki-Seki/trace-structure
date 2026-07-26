"""Run The-Shape-of-Reasoning TDA features on deterministic PRM800K candidate pairs.

This experiment mirrors two existing pipelines so that only the audited
representation changes:

* Source selection is byte-identical to ``exp_sarl_prm800k/exp.py``: the same
  pinned PRM800K phase-2 mirror, the same deterministic SHA-256 question and
  candidate priorities, and therefore exactly the same 2,000 controlled
  local-substitution pairs (same problem, same chosen prefix, same step
  position, only the final +1 / -1 candidate differs).
* Feature extraction is byte-identical to ``exp_tda_trace_pairs/exp.py``: the
  same pinned MPNet encoder, the same Vietoris--Rips filtration, and the same
  28 persistence summaries, followed by the same grouped out-of-fold OLS
  readers.

Two step representations are audited:

* ``paper_segmentation`` applies the official The-Shape-of-Reasoning cleaning
  and sentence segmentation to the joined candidate trace, exactly as in the
  trace-pair experiment.
* ``prm_steps`` uses the human-annotated PRM800K step boundaries directly, so
  the positive and the negative trace of one pair contain exactly the same
  number of points. Because an n-point Vietoris--Rips filtration always emits
  n-1 finite H0 deaths, this variant removes point-cloud cardinality as a
  discriminative axis by construction and isolates content sensitivity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from scipy.stats import skew
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


EXPERIMENT_ID = "tda_prm800k"
RESULT_SCHEMA_VERSION = "1.0"

# PRM800K source pinning: identical to exp_sarl_prm800k/exp.py.
OFFICIAL_REPO_URL = "https://github.com/openai/prm800k"
OFFICIAL_COMMIT = "7ecc794703b2877f63226f2477a49b34f9b25163"
MIRROR_REPO_ID = "codys12/PRM800K"
MIRROR_REVISION = "43f85539c8e4a081c18fc62ba62349c1406a221a"
SOURCE_FILENAME = "phase2_train.jsonl"
SOURCE_SIZE_BYTES = 456_135_365
SOURCE_SHA256 = "1110237feeb51d1bc200cb37b8f965cfdc1036eac7d506094049366fe7dc1089"
SOURCE_RECORD_COUNT = 97_782
EXPECTED_ELIGIBLE_QUESTIONS = 8_704
RANDOM_SEED = 42
SELECTION_VERSION = "question_sha256_nested_priority_v1"

# TDA pipeline pinning: identical to exp_tda_trace_pairs/exp.py.
EMBEDDING_MODEL_ID = "sentence-transformers/all-mpnet-base-v2"
EMBEDDING_MODEL_REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"
GRID_SIZE = 128
SEGMENTATION_VERSION = "paper_line_period_v1_and_prm800k_native_steps"
GROUP_BATCH_SIZE = 16
EMBEDDING_BATCH_SIZE = 64

VARIANTS = ("paper_segmentation", "prm_steps")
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
    "length4": LENGTH_FEATURES,
    "format5": FORMAT_FEATURES,
    "tda28": TDA_FEATURES,
    "tda28_plus_format5": TDA_FEATURES + FORMAT_FEATURES,
}

OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "experiment_outputs"
    / "exp_tda_prm800k"
)
RESULT_PATH = OUTPUT_DIR / "results.jsonl"

_SENTENCE_SPLIT_RE = re.compile(r"(?<=\.)\s+")
_WORD_RE = re.compile(r"[A-Za-z]+|\d+|\\[A-Za-z]+")
_FINAL_RE = re.compile(
    r"final answer|the answer is|therefore,? the answer|\u7b54\u6848\u662f|\u6700\u7ec8\u7b54\u6848",
    re.IGNORECASE,
)
_BOXED_RE = re.compile(r"\\boxed\s*\{")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TDA features on deterministic PRM800K candidate pairs."
    )
    parser.add_argument(
        "--max-groups",
        type=int,
        default=2_000,
        help="Maximum unique questions; zero processes all eligible questions.",
    )
    args = parser.parse_args()
    if args.max_groups < 0:
        parser.error("--max-groups must be zero or a positive integer")
    return args


def clean_text(value: Any) -> str:
    return str(value or "").strip()


def normalize_problem(value: Any) -> str:
    return " ".join(clean_text(value).split())


def stable_sha256(*parts: Any) -> str:
    payload = "\0".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download_and_verify_source() -> Path:
    print(
        f"Resolving {MIRROR_REPO_ID}/{SOURCE_FILENAME} at {MIRROR_REVISION}",
        flush=True,
    )
    downloaded = hf_hub_download(
        repo_id=MIRROR_REPO_ID,
        repo_type="dataset",
        filename=SOURCE_FILENAME,
        revision=MIRROR_REVISION,
    )
    path = Path(downloaded)
    size = path.stat().st_size
    if size != SOURCE_SIZE_BYTES:
        raise ValueError(
            f"Source size mismatch: expected {SOURCE_SIZE_BYTES}, found {size}"
        )
    digest = file_sha256(path)
    if digest != SOURCE_SHA256:
        raise ValueError(
            f"Source SHA256 mismatch: expected {SOURCE_SHA256}, found {digest}"
        )
    print(f"Verified source file: {size:,} bytes, sha256={digest}", flush=True)
    return path


def chosen_completion_text(step: dict[str, Any]) -> str:
    completions = step.get("completions") or []
    chosen_index = step.get("chosen_completion")
    if isinstance(chosen_index, int) and 0 <= chosen_index < len(completions):
        return clean_text(completions[chosen_index].get("text"))

    human_completion = step.get("human_completion")
    if isinstance(human_completion, dict):
        return clean_text(human_completion.get("text"))
    return clean_text(human_completion)


def reconstruct_chosen_trajectory(
    raw_steps: list[dict[str, Any]],
) -> tuple[list[str], list[int]]:
    chosen_steps: list[str] = []
    prefix_lengths: list[int] = []
    for step in raw_steps:
        prefix_lengths.append(len(chosen_steps))
        text = chosen_completion_text(step)
        if text:
            chosen_steps.append(text)
    return chosen_steps, prefix_lengths


def rated_candidates(step: dict[str, Any], rating: int) -> list[tuple[int, str]]:
    selected: list[tuple[int, str]] = []
    for completion_index, completion in enumerate(step.get("completions") or []):
        text = clean_text(completion.get("text"))
        if (
            completion.get("rating") == rating
            and completion.get("flagged") is not True
            and text
        ):
            selected.append((completion_index, text))
    return selected


def candidate_payload(row: dict[str, Any], row_index: int) -> list[dict[str, Any]]:
    if row.get("is_quality_control_question") is True:
        return []
    if row.get("is_initial_screening_question") is True:
        return []

    label = row.get("label") or {}
    finish_reason = label.get("finish_reason")
    if finish_reason not in {"found_error", "solution"}:
        return []

    question = row.get("question") or {}
    problem_text = clean_text(question.get("problem"))
    normalized_problem = normalize_problem(problem_text)
    if not normalized_problem:
        return []

    raw_steps = label.get("steps") or []
    chosen_steps, prefix_lengths = reconstruct_chosen_trajectory(raw_steps)
    if len(chosen_steps) < 2:
        return []

    question_id = hashlib.sha256(normalized_problem.encode("utf-8")).hexdigest()
    candidates: list[dict[str, Any]] = []
    for raw_step_index, step in enumerate(raw_steps):
        shared_prefix_step_count = prefix_lengths[raw_step_index]
        if shared_prefix_step_count + 1 < 2:
            continue
        positives = rated_candidates(step, 1)
        negatives = rated_candidates(step, -1)
        for positive_index, positive_text in positives:
            for negative_index, negative_text in negatives:
                priority = stable_sha256(
                    RANDOM_SEED,
                    question_id,
                    row_index,
                    raw_step_index,
                    positive_index,
                    negative_index,
                )
                candidates.append(
                    {
                        "candidate_priority": priority,
                        "question_priority": stable_sha256(
                            RANDOM_SEED, question_id
                        ),
                        "question_id": question_id,
                        "source_row_index": row_index,
                        "problem_text": problem_text,
                        "ground_truth_answer": clean_text(
                            question.get("ground_truth_answer")
                        ),
                        "generation": row.get("generation"),
                        "finish_reason": finish_reason,
                        "chosen_steps": chosen_steps,
                        "raw_step_index": raw_step_index,
                        "shared_prefix_step_count": shared_prefix_step_count,
                        "positive_completion_index": positive_index,
                        "negative_completion_index": negative_index,
                        "positive_candidate_text": positive_text,
                        "negative_candidate_text": negative_text,
                    }
                )
    return candidates


def scan_and_select(source_path: Path, max_groups: int) -> list[dict[str, Any]]:
    best_by_question: dict[str, dict[str, Any]] = {}
    record_count = 0
    with source_path.open(encoding="utf-8") as handle:
        progress = tqdm(
            handle,
            total=SOURCE_RECORD_COUNT,
            unit="row",
            desc="Scanning PRM800K",
            dynamic_ncols=True,
        )
        for row_index, line in enumerate(progress):
            if not line.strip():
                continue
            record_count += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Malformed source JSON at record {row_index + 1}"
                ) from error
            for candidate in candidate_payload(row, row_index):
                question_id = candidate["question_id"]
                previous = best_by_question.get(question_id)
                if (
                    previous is None
                    or candidate["candidate_priority"]
                    < previous["candidate_priority"]
                ):
                    best_by_question[question_id] = candidate

    if record_count != SOURCE_RECORD_COUNT:
        raise ValueError(
            f"Source record count mismatch: expected {SOURCE_RECORD_COUNT}, "
            f"found {record_count}"
        )
    if len(best_by_question) != EXPECTED_ELIGIBLE_QUESTIONS:
        raise ValueError(
            "Eligible question count mismatch: expected "
            f"{EXPECTED_ELIGIBLE_QUESTIONS}, found {len(best_by_question)}"
        )

    ordered = sorted(
        best_by_question.values(),
        key=lambda item: (item["question_priority"], item["question_id"]),
    )
    selected_count = len(ordered) if max_groups == 0 else min(max_groups, len(ordered))
    selected = ordered[:selected_count]
    print(
        f"Selected {selected_count:,} of {len(best_by_question):,} eligible "
        "unique questions",
        flush=True,
    )
    return selected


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


def compute_tda(embeddings: np.ndarray) -> dict[str, Any]:
    from ripser import ripser

    started = time.perf_counter()
    step_count = int(len(embeddings))
    distance = np.asarray(1.0 - embeddings @ embeddings.T, dtype=np.float32)
    np.clip(distance, 0.0, 2.0, out=distance)
    np.fill_diagonal(distance, 0.0)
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
        "tda28": features,
        "tda_diagnostics": {
            "step_count": step_count,
            "h0_finite_death_count": int(len(h0)),
            "h1_finite_interval_count": int(len(h1)),
        },
        "tda_seconds": time.perf_counter() - started,
    }


def candidate_trace_steps(
    group: dict[str, Any], side: str
) -> dict[str, list[str]]:
    """Return the two step representations for one candidate trace."""
    shared = group["chosen_steps"][: group["shared_prefix_step_count"]]
    candidate_text = group[f"{side}_candidate_text"]
    prm_steps = [*shared, candidate_text]
    joined_text = "\n".join(prm_steps)
    return {
        "joined_text": joined_text,
        "prm_steps": prm_steps,
        "paper_segmentation": extract_steps(joined_text),
    }


def prepare_trace(group: dict[str, Any], side: str) -> dict[str, Any]:
    representations = candidate_trace_steps(group, side)
    joined_text = representations["joined_text"]
    output: dict[str, Any] = {
        "side": side,
        "trace_chars": len(joined_text),
        "format5": format_features(joined_text),
        "variants": {},
    }
    for variant in VARIANTS:
        steps = representations[variant]
        output["variants"][variant] = {
            "status": "ok" if len(steps) >= 2 else "insufficient_steps",
            "steps": steps,
            "length4": length_features(joined_text, steps),
        }
    return output


def encode_steps(
    steps: list[str], embedder: SentenceTransformer
) -> np.ndarray:
    encoded = embedder.encode(
        steps,
        batch_size=EMBEDDING_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.asarray(encoded, dtype=np.float32)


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


def fixed_run_signature() -> dict[str, Any]:
    return {
        "experiment_id": EXPERIMENT_ID,
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "official_commit": OFFICIAL_COMMIT,
        "mirror_repo_id": MIRROR_REPO_ID,
        "mirror_revision": MIRROR_REVISION,
        "source_filename": SOURCE_FILENAME,
        "source_size_bytes": SOURCE_SIZE_BYTES,
        "source_sha256": SOURCE_SHA256,
        "source_record_count": SOURCE_RECORD_COUNT,
        "eligible_question_count": EXPECTED_ELIGIBLE_QUESTIONS,
        "selection_version": SELECTION_VERSION,
        "embedding_model_id": EMBEDDING_MODEL_ID,
        "embedding_model_revision": EMBEDDING_MODEL_REVISION,
        "segmentation_version": SEGMENTATION_VERSION,
        "grid_size": GRID_SIZE,
        "random_seed": RANDOM_SEED,
        "variants": list(VARIANTS),
        "tda_features": list(TDA_FEATURES),
        "length_features": list(LENGTH_FEATURES),
        "format_features": list(FORMAT_FEATURES),
        "readers": list(READER_FEATURES),
        "package_versions": package_versions(),
    }


def read_existing_results(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    records: dict[str, dict[str, Any]] = {}
    with path.open("rb+") as handle:
        while True:
            line_start = handle.tell()
            raw_line = handle.readline()
            if not raw_line:
                break
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                remainder = handle.read()
                if remainder.strip():
                    raise ValueError(
                        f"Malformed non-final JSONL row at byte {line_start}"
                    ) from error
                handle.seek(line_start)
                handle.truncate()
                print(f"Removed a partial trailing row from {path}", flush=True)
                break
            question_id = record.get("source", {}).get("question_id")
            if not question_id:
                raise ValueError(f"Missing question_id at byte {line_start}")
            if question_id in records:
                raise ValueError(
                    f"Duplicate question_id in existing results: {question_id}"
                )
            records[question_id] = record
    return records


def validate_existing_results(
    existing: dict[str, dict[str, Any]], selected: list[dict[str, Any]]
) -> None:
    target_ids = {item["question_id"] for item in selected}
    unexpected_ids = sorted(set(existing) - target_ids)
    if unexpected_ids:
        preview = ", ".join(unexpected_ids[:3])
        raise ValueError(
            "Existing results contain questions outside the requested nested "
            f"sample: {preview}. Increase --max-groups or remove the output."
        )
    expected_signature = fixed_run_signature()
    for question_id, record in existing.items():
        if record.get("run_signature") != expected_signature:
            raise ValueError(
                f"Run signature mismatch for existing question {question_id}"
            )


def feature_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value for key, value in record.items() if key not in {"cv", "readers"}
    }


def create_result_records(
    groups: list[dict[str, Any]],
    embedder: SentenceTransformer,
    device: str,
) -> list[dict[str, Any]]:
    batch_started = time.perf_counter()
    prepared: list[dict[str, Any]] = []
    flat_steps: list[str] = []
    slices: list[dict[str, tuple[int, int]]] = []
    for group in groups:
        for side in ("positive", "negative"):
            trace = prepare_trace(group, side)
            trace_slices: dict[str, tuple[int, int]] = {}
            for variant in VARIANTS:
                steps = trace["variants"][variant]["steps"]
                if trace["variants"][variant]["status"] == "ok":
                    start = len(flat_steps)
                    flat_steps.extend(steps)
                    trace_slices[variant] = (start, len(steps))
            prepared.append(trace)
            slices.append(trace_slices)

    embeddings = encode_steps(flat_steps, embedder) if flat_steps else None
    for trace, trace_slices in zip(prepared, slices, strict=True):
        for variant in VARIANTS:
            variant_output = trace["variants"][variant]
            if variant_output["status"] != "ok":
                variant_output["tda28"] = None
                variant_output["tda_diagnostics"] = None
                continue
            start, count = trace_slices[variant]
            variant_output.update(compute_tda(embeddings[start : start + count]))

    records: list[dict[str, Any]] = []
    signature = fixed_run_signature()
    for group_index, group in enumerate(groups):
        positive = prepared[2 * group_index]
        negative = prepared[2 * group_index + 1]
        records.append(
            {
                "result_schema_version": RESULT_SCHEMA_VERSION,
                "experiment_id": EXPERIMENT_ID,
                "source": {
                    "dataset_name": "PRM800K",
                    "split": "phase2_train",
                    "official_repo_url": OFFICIAL_REPO_URL,
                    "official_commit": OFFICIAL_COMMIT,
                    "mirror_repo_id": MIRROR_REPO_ID,
                    "mirror_revision": MIRROR_REVISION,
                    "source_row_index": group["source_row_index"],
                    "question_id": group["question_id"],
                    "problem_text": group["problem_text"],
                    "question_priority": group["question_priority"],
                    "candidate_priority": group["candidate_priority"],
                },
                "run_signature": signature,
                "candidate_pair": {
                    "raw_step_index": group["raw_step_index"],
                    "shared_prefix_step_count": group["shared_prefix_step_count"],
                    "candidate_trace_step_count": group["shared_prefix_step_count"]
                    + 1,
                },
                "positive": positive,
                "negative": negative,
                "runtime": {
                    "device": device,
                    "groups_in_batch": len(groups),
                    "batch_wall_seconds": time.perf_counter() - batch_started,
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                },
            }
        )
    return records


def reader_matrix(
    trace: dict[str, Any], variant: str, reader: str
) -> list[float]:
    variant_output = trace["variants"][variant]
    if reader == "length4":
        return [float(variant_output["length4"][name]) for name in LENGTH_FEATURES]
    if reader == "format5":
        return [float(trace["format5"][name]) for name in FORMAT_FEATURES]
    if reader == "tda28":
        return [float(variant_output["tda28"][name]) for name in TDA_FEATURES]
    if reader == "tda28_plus_format5":
        return reader_matrix(trace, variant, "tda28") + reader_matrix(
            trace, variant, "format5"
        )
    raise KeyError(reader)


def add_grouped_oof(records: list[dict[str, Any]]) -> None:
    for record in records:
        record["cv"] = {}
        record["readers"] = {}
    for variant in VARIANTS:
        valid = [
            record
            for record in records
            if record["positive"]["variants"][variant]["status"] == "ok"
            and record["negative"]["variants"][variant]["status"] == "ok"
        ]
        for record in records:
            if record not in valid:
                reasons = [
                    f"{side}_{record[side]['variants'][variant]['status']}"
                    for side in ("positive", "negative")
                    if record[side]["variants"][variant]["status"] != "ok"
                ]
                if reasons:
                    record["cv"][variant] = {
                        "eligible": False,
                        "strategy": "StratifiedGroupKFold",
                        "group_key": "question_id",
                        "fold": None,
                        "exclusion_reasons": reasons,
                    }
                    record["readers"][variant] = {
                        reader: None for reader in READER_FEATURES
                    }
        if not valid:
            raise ValueError(f"No valid pairs for variant {variant}")
        question_ids = np.asarray(
            [
                record["source"]["question_id"]
                for record in valid
                for _ in range(2)
            ],
            dtype=object,
        )
        labels = np.asarray(
            [label for _ in valid for label in (1, 0)], dtype=np.int64
        )
        unique_questions = np.unique(question_ids)
        n_splits = min(5, len(unique_questions))
        if n_splits < 2:
            raise ValueError("At least two unique questions are required for OOF")
        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=RANDOM_SEED,
        )
        dummy = np.zeros((len(labels), 1), dtype=np.float64)
        fold_ids = np.full(len(labels), -1, dtype=np.int64)
        for fold, (train_index, test_index) in enumerate(
            splitter.split(dummy, labels, groups=question_ids)
        ):
            if set(question_ids[train_index]) & set(question_ids[test_index]):
                raise AssertionError("question_id leaked across OOF folds")
            fold_ids[test_index] = fold
        if np.any(fold_ids < 0):
            raise AssertionError("OOF fold assignment is incomplete")
        scores_by_reader: dict[str, np.ndarray] = {}
        for reader in READER_FEATURES:
            matrix = np.asarray(
                [
                    reader_matrix(record[side], variant, reader)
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
                raise AssertionError(f"Reader {reader} produced non-finite scores")
            scores_by_reader[reader] = scores
        for index, record in enumerate(valid):
            fold = int(fold_ids[2 * index])
            if fold != int(fold_ids[2 * index + 1]):
                raise AssertionError("Pair sides were assigned different folds")
            record["cv"][variant] = {
                "eligible": True,
                "strategy": "StratifiedGroupKFold",
                "group_key": "question_id",
                "n_splits": n_splits,
                "fold": fold,
                "exclusion_reasons": [],
            }
            record["readers"][variant] = {}
            for reader, scores in scores_by_reader.items():
                positive_score = float(scores[2 * index])
                negative_score = float(scores[2 * index + 1])
                record["readers"][variant][reader] = {
                    "positive_score": positive_score,
                    "negative_score": negative_score,
                    "difference": positive_score - negative_score,
                }


def publish_results(records: list[dict[str, Any]], final_path: Path) -> None:
    final_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = final_path.with_suffix(final_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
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
    temporary.replace(final_path)


def main() -> None:
    args = parse_args()
    source_path = download_and_verify_source()
    selected = scan_and_select(source_path, args.max_groups)
    selected_ids = [item["question_id"] for item in selected]
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError("The selected sample contains duplicate question IDs")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = OUTPUT_DIR / "features_checkpoint.jsonl"
    existing = read_existing_results(checkpoint_path)
    validate_existing_results(existing, selected)
    pending = [item for item in selected if item["question_id"] not in existing]

    if pending:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(
            f"Loading {EMBEDDING_MODEL_ID} revision={EMBEDDING_MODEL_REVISION} "
            f"on {device}",
            flush=True,
        )
        embedder = SentenceTransformer(
            EMBEDDING_MODEL_ID,
            revision=EMBEDDING_MODEL_REVISION,
            device=device,
        )
        print(f"Extracting features for {len(pending):,} pending questions")
        with checkpoint_path.open("a", encoding="utf-8") as handle:
            progress = tqdm(
                total=len(pending),
                unit="question",
                desc="TDA on PRM800K",
                dynamic_ncols=True,
            )
            for start in range(0, len(pending), GROUP_BATCH_SIZE):
                batch = pending[start : start + GROUP_BATCH_SIZE]
                for record in create_result_records(batch, embedder, device):
                    existing[record["source"]["question_id"]] = record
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
    else:
        print("All selected feature records are reusable")

    records = [feature_record(existing[qid]) for qid in selected_ids]
    add_grouped_oof(records)
    publish_results(records, RESULT_PATH)
    checkpoint_path.unlink(missing_ok=True)
    print(f"Wrote {len(records):,} OOF result groups to {RESULT_PATH}")


if __name__ == "__main__":
    main()
