"""Run the SARL structure score on one ReasoningTracePairs config."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import torch
from datasets import Dataset, load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from tqdm import tqdm


EXPERIMENT_ID = "sarl_trace_pairs"
RESULT_SCHEMA_VERSION = "1.0"
DATASET_ID = "Ki-Seki/ReasoningTracePairs"
DATASET_REVISION = "74408dea2b9f5adcafe6192ee6fa129a8c3bb617"
EMBEDDING_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
EMBEDDING_MODEL_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
SUPPORTED_SUBSETS = (
    "openr1-math",
    "acemath-mixed",
    "opencode-reasoning2",
    "general-agentbench",
)
RANDOM_SEED = 42
EMBEDDING_BATCH_SIZE = 16
GROUP_BATCH_SIZE = 8
EMBEDDING_EXECUTION_VERSION = "cross_trace_batch_v2_adaptive_oom"
SEGMENTATION_VERSION = "sarl_markers_v1_with_full_text_fallback"
DATASET_SNAPSHOT_ENV = "REASONING_TRACE_PAIRS_SNAPSHOT"
OUTPUT_DIR = Path(
    os.environ.get(
        "SARL_TRACE_PAIRS_OUTPUT_DIR",
        str(
            Path(__file__).resolve().parents[1]
            / "experiment_outputs"
            / "exp_sarl_trace_pairs"
        ),
    )
)

_THINK_PATTERNS = (
    ("think_tag", re.compile(r"<think>\s*([\s\S]*?)\s*</think>", re.IGNORECASE)),
    (
        "think_bracket",
        re.compile(r"\[THINK\]\s*([\s\S]*?)\s*\[/THINK\]", re.IGNORECASE),
    ),
)
_STEP_MARKER_RE = re.compile(
    r"(?:^|\n)"
    r"(?:"
    r"Wait[,. ]|Hmm[,. ]|Actually[,. ]|No[,. ]|"
    r"Let me (?:re|try|check|verify|reconsider|re-examine|think)|"
    r"I (?:made an error|was wrong|need to reconsider)|"
    r"Alternatively[,. ]|Another (?:approach|way|method)|"
    r"Let me verify|Let me check|Checking:|Indeed[,. ]|"
    r"This confirms|So the answer|The answer is|"
    r"Step \d+[:.)]|"
    r"First[,. ]|Second[,. ]|Third[,. ]|Next[,. ]|Finally[,. ]|"
    r"Therefore[,. ]|Thus[,. ]|Hence[,. ]|So[,. ]"
    r")",
    re.MULTILINE | re.IGNORECASE,
)
_MIN_STEP_LENGTH = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the SARL score on one ReasoningTracePairs config."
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
    """Use a complete think block when present, otherwise use the full trace."""
    for mode, pattern in _THINK_PATTERNS:
        match = pattern.search(trace_text)
        if match:
            return match.group(1).strip(), mode
    return trace_text.strip(), "full_trace_fallback"


def split_on_markers(text: str) -> list[str]:
    boundaries = [match.start() for match in _STEP_MARKER_RE.finditer(text)]
    if not boundaries:
        return [text]

    fragments: list[str] = []
    previous = 0
    for boundary in boundaries:
        fragment = text[previous:boundary].strip()
        if fragment:
            fragments.append(fragment)
        previous = boundary
    tail = text[previous:].strip()
    if tail:
        fragments.append(tail)
    return fragments


def extract_steps(reasoning_text: str) -> list[str]:
    """Apply the SARL paragraph and discourse-marker segmentation rules."""
    text = reasoning_text.strip()
    if not text:
        return []

    paragraphs = [part.strip() for part in re.split(r"\n{2,}", text) if part.strip()]
    steps: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) > 200:
            fragments = split_on_markers(paragraph)
            if len(fragments) > 1:
                steps.extend(
                    fragment
                    for fragment in fragments
                    if len(fragment) >= _MIN_STEP_LENGTH
                )
                continue
        if len(paragraph) >= _MIN_STEP_LENGTH:
            steps.append(paragraph)

    if not steps:
        steps = [
            line.strip()
            for line in text.splitlines()
            if len(line.strip()) >= _MIN_STEP_LENGTH
        ]
    return steps


def encode_steps(
    steps: list[str], embedder: SentenceTransformer
) -> tuple[np.ndarray, int]:
    batch_size = EMBEDDING_BATCH_SIZE
    while True:
        try:
            encoded = embedder.encode(
                steps,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return np.asarray(encoded, dtype=np.float32), batch_size
        except torch.OutOfMemoryError:
            if batch_size == 1:
                raise
            previous_batch_size = batch_size
            batch_size = max(1, batch_size // 2)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"Embedding batch size {previous_batch_size} ran out of memory; "
            f"retrying with {batch_size}",
            flush=True,
        )


def build_graph(embeddings: np.ndarray) -> tuple[nx.Graph, list[int]]:
    """Build the official undirected graph from cross-cluster transitions."""
    cluster_count = min(max(2, int(math.sqrt(len(embeddings)))), len(embeddings))
    labels = KMeans(
        n_clusters=cluster_count,
        n_init=10,
        random_state=RANDOM_SEED,
    ).fit_predict(embeddings)
    cluster_sequence = [int(label) for label in labels]

    graph = nx.Graph()
    for index in range(len(cluster_sequence) - 1):
        source = cluster_sequence[index]
        target = cluster_sequence[index + 1]
        if source == target:
            continue
        distance = float(np.linalg.norm(embeddings[index] - embeddings[index + 1]))
        if graph.has_edge(source, target):
            previous_count = int(graph[source][target]["transition_count"])
            previous_distance = float(
                graph[source][target]["mean_embedding_distance"]
            )
            graph[source][target]["mean_embedding_distance"] = (
                previous_distance * previous_count + distance
            ) / (previous_count + 1)
            graph[source][target]["transition_count"] = previous_count + 1
        else:
            graph.add_edge(
                source,
                target,
                mean_embedding_distance=distance,
                transition_count=1,
            )
    return graph, cluster_sequence


def score_graph(graph: nx.Graph) -> dict[str, Any]:
    node_count = graph.number_of_nodes()
    edge_count = graph.number_of_edges()
    connected = bool(node_count > 0 and nx.is_connected(graph))

    if node_count <= 1:
        clustering_coefficient = 0.0
        average_path_length = None
        global_contribution = 0.0
    else:
        clustering_coefficient = float(nx.average_clustering(graph))
        try:
            average_path_length = float(nx.average_shortest_path_length(graph))
            global_contribution = min(1.0 / (1.0 + average_path_length), 0.5)
        except nx.NetworkXError:
            average_path_length = None
            global_contribution = 0.0

    local_contribution = 0.5 * clustering_coefficient
    return {
        "num_graph_nodes": node_count,
        "num_edges": edge_count,
        "graph_connected": connected,
        "clustering_coefficient": clustering_coefficient,
        "average_shortest_path_length": average_path_length,
        "local_contribution": local_contribution,
        "global_contribution": global_contribution,
        "score": local_contribution + global_contribution,
    }


def serialize_graph(
    graph: nx.Graph, cluster_sequence: list[int]
) -> dict[str, Any]:
    assigned_cluster_ids = sorted(set(cluster_sequence))
    graph_node_ids = sorted(int(node) for node in graph.nodes())
    step_indices_by_cluster: dict[int, list[int]] = {
        cluster_id: [] for cluster_id in assigned_cluster_ids
    }
    for step_index, cluster_id in enumerate(cluster_sequence):
        step_indices_by_cluster[cluster_id].append(step_index)

    nodes = [
        {
            "id": cluster_id,
            "step_count": len(step_indices_by_cluster[cluster_id]),
            "step_indices": step_indices_by_cluster[cluster_id],
        }
        for cluster_id in graph_node_ids
    ]
    edges = [
        {
            "source": int(source),
            "target": int(target),
            "transition_count": int(attributes["transition_count"]),
            "mean_embedding_distance": float(
                attributes["mean_embedding_distance"]
            ),
        }
        for source, target, attributes in sorted(
            graph.edges(data=True), key=lambda item: (int(item[0]), int(item[1]))
        )
    ]
    return {
        "directed": False,
        "multigraph": False,
        "cluster_sequence": cluster_sequence,
        "nodes": nodes,
        "edges": edges,
        "omitted_assigned_cluster_ids": sorted(
            set(assigned_cluster_ids) - set(graph_node_ids)
        ),
    }


def prepare_trace(trace: dict[str, str]) -> dict[str, Any]:
    started = time.perf_counter()
    trace_text = trace["trace_text"]
    reasoning_text, extraction_mode = extract_reasoning_text(trace_text)
    step_texts = extract_steps(reasoning_text)
    return {
        "trace_id": trace["trace_id"],
        "extraction_mode": extraction_mode,
        "trace_chars": len(trace_text),
        "reasoning_chars": len(reasoning_text),
        "step_texts": step_texts,
        "preparation_seconds": time.perf_counter() - started,
    }


def finalize_trace(
    prepared: dict[str, Any],
    embeddings: np.ndarray | None,
    embedding_seconds: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    step_texts = prepared["step_texts"]

    if len(step_texts) < 2:
        result = {
            "trace_id": prepared["trace_id"],
            "status": "insufficient_steps",
            "extraction_mode": prepared["extraction_mode"],
            "trace_chars": prepared["trace_chars"],
            "reasoning_chars": prepared["reasoning_chars"],
            "num_steps": len(step_texts),
            "num_assigned_clusters": 0,
            "num_graph_nodes": 0,
            "num_edges": 0,
            "graph_connected": False,
            "clustering_coefficient": 0.0,
            "average_shortest_path_length": None,
            "local_contribution": 0.0,
            "global_contribution": 0.0,
            "score": 0.0,
            "steps": [
                {"index": index, "text": text, "cluster_id": None}
                for index, text in enumerate(step_texts)
            ],
            "graph": {
                "directed": False,
                "multigraph": False,
                "cluster_sequence": [],
                "nodes": [],
                "edges": [],
                "omitted_assigned_cluster_ids": [],
            },
        }
        graph_seconds = time.perf_counter() - started
        result["elapsed_seconds"] = (
            prepared["preparation_seconds"] + embedding_seconds + graph_seconds
        )
        return result

    if embeddings is None or len(embeddings) != len(step_texts):
        raise ValueError(f"Missing embeddings for trace {prepared['trace_id']}")
    graph, cluster_sequence = build_graph(embeddings)
    score_fields = score_graph(graph)
    graph_data = serialize_graph(graph, cluster_sequence)
    result = {
        "trace_id": prepared["trace_id"],
        "status": "ok",
        "extraction_mode": prepared["extraction_mode"],
        "trace_chars": prepared["trace_chars"],
        "reasoning_chars": prepared["reasoning_chars"],
        "num_steps": len(step_texts),
        "num_assigned_clusters": len(set(cluster_sequence)),
        **score_fields,
        "steps": [
            {"index": index, "text": text, "cluster_id": cluster_sequence[index]}
            for index, text in enumerate(step_texts)
        ],
        "graph": graph_data,
    }
    graph_seconds = time.perf_counter() - started
    result["elapsed_seconds"] = (
        prepared["preparation_seconds"] + embedding_seconds + graph_seconds
    )
    return result


def score_trace_batch(
    traces: list[dict[str, str]], embedder: SentenceTransformer
) -> tuple[list[dict[str, Any]], int | None]:
    prepared_traces = [prepare_trace(trace) for trace in traces]
    valid_indices = [
        index
        for index, prepared in enumerate(prepared_traces)
        if len(prepared["step_texts"]) >= 2
    ]
    embeddings_by_index: list[np.ndarray | None] = [None] * len(prepared_traces)
    embedding_seconds_by_index = [0.0] * len(prepared_traces)
    embedding_batch_size_used: int | None = None

    if valid_indices:
        all_steps = [
            step
            for index in valid_indices
            for step in prepared_traces[index]["step_texts"]
        ]
        embedding_started = time.perf_counter()
        all_embeddings, embedding_batch_size_used = encode_steps(
            all_steps, embedder
        )
        total_embedding_seconds = time.perf_counter() - embedding_started
        total_steps = len(all_steps)
        offset = 0
        for index in valid_indices:
            prepared = prepared_traces[index]
            step_count = len(prepared["step_texts"])
            embeddings_by_index[index] = all_embeddings[offset : offset + step_count]
            embedding_seconds_by_index[index] = (
                total_embedding_seconds * step_count / total_steps
            )
            offset += step_count
        if offset != len(all_embeddings):
            raise AssertionError("Embedding slices do not cover the encoded steps")

    return (
        [
            finalize_trace(
                prepared,
                embeddings_by_index[index],
                embedding_seconds_by_index[index],
            )
            for index, prepared in enumerate(prepared_traces)
        ],
        embedding_batch_size_used,
    )


def score_trace(
    trace: dict[str, str], embedder: SentenceTransformer
) -> dict[str, Any]:
    trace_results, _ = score_trace_batch([trace], embedder)
    return trace_results[0]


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
    for label in ("positive_traces", "negative_traces"):
        trace = row[label][0]
        if set(trace) != {"trace_id", "trace_text"}:
            raise ValueError(f"Unexpected trace fields in group {row['group_id']}")


def select_groups(dataset: Dataset, max_groups: int) -> Dataset:
    selected_count = len(dataset) if max_groups == 0 else min(max_groups, len(dataset))
    return dataset.shuffle(seed=RANDOM_SEED).select(range(selected_count))


def read_existing_results(path: Path) -> dict[str, dict[str, Any]]:
    """Read completed rows and remove only a malformed trailing partial line."""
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
                print(f"Removed a partial trailing row from {path}")
                break
            group_id = record.get("dataset", {}).get("group_id")
            if not group_id:
                raise ValueError(f"Missing group_id at byte {line_start}")
            if group_id in records:
                raise ValueError(f"Duplicate group_id in existing results: {group_id}")
            records[group_id] = record
    return records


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
        "random_seed": RANDOM_SEED,
        "embedding_batch_size": EMBEDDING_BATCH_SIZE,
        "group_batch_size": GROUP_BATCH_SIZE,
        "embedding_execution_version": EMBEDDING_EXECUTION_VERSION,
        **(
            {"dataset_snapshot": str(Path(snapshot).expanduser().resolve())}
            if (snapshot := os.environ.get(DATASET_SNAPSHOT_ENV))
            else {}
        ),
    }


def validate_existing_results(
    existing: dict[str, dict[str, Any]], subset: str, target_ids: set[str]
) -> None:
    expected = fixed_run_signature(subset)
    unexpected_ids = sorted(set(existing) - target_ids)
    if unexpected_ids:
        preview = ", ".join(unexpected_ids[:3])
        raise ValueError(
            "Existing results contain groups outside the requested deterministic sample: "
            f"{preview}. Use a max-groups value at least as large as the existing run."
        )
    for group_id, record in existing.items():
        actual = record.get("run_signature")
        if actual != expected:
            raise ValueError(f"Run signature mismatch for existing group {group_id}")


def create_result_records(
    rows: list[dict[str, Any]],
    subset: str,
    embedder: SentenceTransformer,
    device: str,
) -> list[dict[str, Any]]:
    started = time.perf_counter()
    traces = [
        trace
        for row in rows
        for trace in (row["positive_traces"][0], row["negative_traces"][0])
    ]
    trace_results, embedding_batch_size_used = score_trace_batch(traces, embedder)
    records: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        positive = trace_results[2 * index]
        negative = trace_results[2 * index + 1]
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
                "run_signature": fixed_run_signature(subset),
                "runtime": {
                    "device": device,
                    "model_load_source": "huggingface_hub",
                    "timing_mode": "proportional_batch_allocation",
                    "embedding_batch_size_used": embedding_batch_size_used,
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                },
                "positive": positive,
                "negative": negative,
                "pair": {
                    "score_difference": positive["score"] - negative["score"],
                },
                "elapsed_seconds": (
                    positive["elapsed_seconds"] + negative["elapsed_seconds"]
                ),
            }
        )
    batch_wall_seconds = time.perf_counter() - started
    for record in records:
        record["runtime"]["groups_in_batch"] = len(rows)
        record["runtime"]["batch_wall_seconds"] = batch_wall_seconds
    return records


def load_selected_groups(subset: str, max_groups: int) -> Dataset:
    snapshot_value = os.environ.get(DATASET_SNAPSHOT_ENV)
    if snapshot_value:
        snapshot = Path(snapshot_value).expanduser().resolve()
        data_files = sorted((snapshot / subset).glob("*.parquet"))
        if not data_files:
            raise FileNotFoundError(
                f"No Parquet files found for {subset} under {snapshot}"
            )
        print(f"Using {len(data_files)} local Parquet file(s) from {snapshot}")
        dataset = load_dataset(
            "parquet",
            data_files={"train": [str(p) for p in data_files]},
            split="train",
        )
    else:
        print(f"Loading {DATASET_ID} config={subset} revision={DATASET_REVISION}")
        dataset = load_dataset(
            DATASET_ID,
            subset,
            split="train",
            revision=DATASET_REVISION,
        )
    selected = select_groups(dataset, max_groups)
    print(f"Selected {len(selected):,} of {len(dataset):,} groups")
    return selected


def main() -> None:
    args = parse_args()
    selected = load_selected_groups(args.subset, args.max_groups)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_path = OUTPUT_DIR / f"results_{args.subset}.jsonl"
    existing = read_existing_results(result_path)
    selected_group_ids = list(selected["group_id"])
    if len(selected_group_ids) != len(set(selected_group_ids)):
        raise ValueError("The selected dataset contains duplicate group_id values")
    target_ids = set(selected_group_ids)
    validate_existing_results(existing, args.subset, target_ids)
    pending_count = len(target_ids - set(existing))

    if pending_count == 0:
        print(f"All {len(selected):,} selected groups are already complete")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"Loading {EMBEDDING_MODEL_ID} revision={EMBEDDING_MODEL_REVISION} "
        f"from Hugging Face on {device}"
    )
    embedder = SentenceTransformer(
        EMBEDDING_MODEL_ID,
        revision=EMBEDDING_MODEL_REVISION,
        device=device,
    )

    print(f"Writing {pending_count:,} pending groups to {result_path}")
    with result_path.open("a", encoding="utf-8") as handle:
        progress = tqdm(
            total=pending_count,
            unit="group",
            dynamic_ncols=True,
            desc=args.subset,
        )
        row_batch: list[dict[str, Any]] = []

        def process_batch(rows: list[dict[str, Any]]) -> None:
            if not rows:
                return
            records = create_result_records(
                rows,
                args.subset,
                embedder,
                device,
            )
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
            seconds_per_group = records[0]["runtime"]["batch_wall_seconds"] / len(
                records
            )
            progress.set_postfix(
                seconds_per_group=f"{seconds_per_group:.2f}", refresh=False
            )
            progress.update(len(records))

        for dataset_row in selected:
            row = dict(dataset_row)
            if row["group_id"] in existing:
                continue
            validate_dataset_row(row)
            row_batch.append(row)
            if len(row_batch) == GROUP_BATCH_SIZE:
                process_batch(row_batch)
                row_batch = []
        process_batch(row_batch)
        progress.close()
    print(f"Completed {len(selected):,} groups for {args.subset}")


if __name__ == "__main__":
    main()
