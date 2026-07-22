"""Run the SARL graph score on deterministic PRM800K candidate pairs and prefixes."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from tqdm import tqdm


EXPERIMENT_ID = "sarl_prm800k"
RESULT_SCHEMA_VERSION = "1.0"
OFFICIAL_REPO_URL = "https://github.com/openai/prm800k"
OFFICIAL_COMMIT = "7ecc794703b2877f63226f2477a49b34f9b25163"
MIRROR_REPO_ID = "codys12/PRM800K"
MIRROR_REVISION = "43f85539c8e4a081c18fc62ba62349c1406a221a"
SOURCE_FILENAME = "phase2_train.jsonl"
SOURCE_SIZE_BYTES = 456_135_365
SOURCE_SHA256 = "1110237feeb51d1bc200cb37b8f965cfdc1036eac7d506094049366fe7dc1089"
SOURCE_RECORD_COUNT = 97_782
EXPECTED_ELIGIBLE_QUESTIONS = 8_704
EXPECTED_2000_PREFIX_POINTS = 9_235
EMBEDDING_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
EMBEDDING_MODEL_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
RANDOM_SEED = 42
EMBEDDING_BATCH_SIZE = 16
GROUP_BATCH_SIZE = 8
SELECTION_VERSION = "question_sha256_nested_priority_v1"
TRAJECTORY_VERSION = "chosen_completion_only_v1"
GRAPH_VERSION = "sarl_undirected_cross_cluster_v1"
OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "experiment_outputs"
    / "exp_sarl_prm800k"
)
RESULT_PATH = OUTPUT_DIR / "results.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the SARL score on deterministic PRM800K pairs and prefixes."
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


def rated_candidates(
    step: dict[str, Any], rating: int
) -> list[tuple[int, str]]:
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


def candidate_payload(
    row: dict[str, Any], row_index: int
) -> list[dict[str, Any]]:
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
    prefix_point_count = sum(len(item["chosen_steps"]) - 1 for item in selected)
    if selected_count == 2_000 and prefix_point_count != EXPECTED_2000_PREFIX_POINTS:
        raise ValueError(
            "Selected prefix point count mismatch: expected "
            f"{EXPECTED_2000_PREFIX_POINTS}, found {prefix_point_count}"
        )
    print(
        f"Selected {selected_count:,} of {len(best_by_question):,} eligible unique "
        f"questions with {prefix_point_count:,} prefix points",
        flush=True,
    )
    return selected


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


def build_graph(
    embeddings: np.ndarray,
) -> tuple[nx.Graph, list[int], int]:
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
    return graph, cluster_sequence, cluster_count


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


def score_embeddings(embeddings: np.ndarray) -> dict[str, Any]:
    if len(embeddings) < 2:
        raise ValueError("Every scored trace must contain at least two steps")
    graph, cluster_sequence, cluster_count = build_graph(embeddings)
    result = {
        "num_steps": int(len(embeddings)),
        "assigned_cluster_count": int(len(set(cluster_sequence))),
        "configured_cluster_count": int(cluster_count),
        **score_graph(graph),
        "graph": serialize_graph(graph, cluster_sequence),
    }
    for field in (
        "clustering_coefficient",
        "local_contribution",
        "global_contribution",
        "score",
    ):
        if not math.isfinite(float(result[field])):
            raise ValueError(f"Non-finite graph metric: {field}={result[field]}")
    path_length = result["average_shortest_path_length"]
    if path_length is not None and not math.isfinite(float(path_length)):
        raise ValueError(f"Non-finite average path length: {path_length}")
    return result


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
        "embedding_model_id": EMBEDDING_MODEL_ID,
        "embedding_model_revision": EMBEDDING_MODEL_REVISION,
        "random_seed": RANDOM_SEED,
        "embedding_batch_size": EMBEDDING_BATCH_SIZE,
        "group_batch_size": GROUP_BATCH_SIZE,
        "selection_version": SELECTION_VERSION,
        "trajectory_version": TRAJECTORY_VERSION,
        "graph_version": GRAPH_VERSION,
        "prefix_min_steps": 2,
    }


def read_existing_results(path: Path) -> dict[str, dict[str, Any]]:
    """Read complete rows and remove only a malformed trailing partial row."""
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
            "Existing results contain questions outside the requested nested sample: "
            f"{preview}. Increase --max-groups or remove the incompatible output."
        )
    expected_signature = fixed_run_signature()
    for question_id, record in existing.items():
        if record.get("run_signature") != expected_signature:
            raise ValueError(
                f"Run signature mismatch for existing question {question_id}"
            )
        curve = record.get("chosen_trajectory_prefix_curve") or []
        if not curve:
            raise ValueError(f"Missing prefix curve for existing question {question_id}")


def create_result_records(
    groups: list[dict[str, Any]],
    embedder: SentenceTransformer,
    device: str,
) -> list[dict[str, Any]]:
    batch_started = time.perf_counter()
    all_texts: list[str] = []
    slices: list[tuple[int, int]] = []
    for group in groups:
        start = len(all_texts)
        all_texts.extend(group["chosen_steps"])
        all_texts.append(group["positive_candidate_text"])
        all_texts.append(group["negative_candidate_text"])
        slices.append((start, len(group["chosen_steps"])))

    embedding_started = time.perf_counter()
    all_embeddings, embedding_batch_size_used = encode_steps(all_texts, embedder)
    embedding_seconds = time.perf_counter() - embedding_started
    records: list[dict[str, Any]] = []

    for group, (start, chosen_count) in zip(groups, slices, strict=True):
        chosen_embeddings = all_embeddings[start : start + chosen_count]
        positive_embedding = all_embeddings[start + chosen_count]
        negative_embedding = all_embeddings[start + chosen_count + 1]
        shared_count = group["shared_prefix_step_count"]
        shared_embeddings = chosen_embeddings[:shared_count]
        positive_trace_embeddings = np.concatenate(
            [shared_embeddings, positive_embedding[None, :]], axis=0
        )
        negative_trace_embeddings = np.concatenate(
            [shared_embeddings, negative_embedding[None, :]], axis=0
        )
        positive_graph = score_embeddings(positive_trace_embeddings)
        negative_graph = score_embeddings(negative_trace_embeddings)

        prefix_curve = [
            {
                "prefix_step_count": prefix_step_count,
                "graph_result": score_embeddings(
                    chosen_embeddings[:prefix_step_count]
                ),
            }
            for prefix_step_count in range(2, chosen_count + 1)
        ]
        if len(prefix_curve) != chosen_count - 1:
            raise AssertionError("Prefix curve length does not match chosen trajectory")

        differences = {
            f"{field}_difference": float(
                positive_graph[field] - negative_graph[field]
            )
            for field in (
                "score",
                "local_contribution",
                "global_contribution",
            )
        }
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
                    "source_filename": SOURCE_FILENAME,
                    "source_size_bytes": SOURCE_SIZE_BYTES,
                    "source_sha256": SOURCE_SHA256,
                    "source_row_index": group["source_row_index"],
                    "question_id": group["question_id"],
                    "problem_text": group["problem_text"],
                    "ground_truth_answer": group["ground_truth_answer"],
                    "generation": group["generation"],
                    "finish_reason": group["finish_reason"],
                    "question_priority": group["question_priority"],
                    "candidate_priority": group["candidate_priority"],
                },
                "run_signature": fixed_run_signature(),
                "chosen_trajectory": {
                    "step_count": chosen_count,
                    "steps": group["chosen_steps"],
                },
                "candidate_pair": {
                    "raw_step_index": group["raw_step_index"],
                    "shared_prefix_step_count": shared_count,
                    "candidate_trace_step_count": shared_count + 1,
                    "positive_completion_index": group[
                        "positive_completion_index"
                    ],
                    "negative_completion_index": group[
                        "negative_completion_index"
                    ],
                    "positive": {
                        "candidate_text": group["positive_candidate_text"],
                        "rating": 1,
                        "graph_result": positive_graph,
                    },
                    "negative": {
                        "candidate_text": group["negative_candidate_text"],
                        "rating": -1,
                        "graph_result": negative_graph,
                    },
                    **differences,
                },
                "chosen_trajectory_prefix_curve": prefix_curve,
                "runtime": {
                    "device": device,
                    "model_load_source": "huggingface_hub",
                    "embedding_batch_size_used": embedding_batch_size_used,
                    "embedding_seconds_for_batch": embedding_seconds,
                    "groups_in_batch": len(groups),
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                },
            }
        )

    batch_wall_seconds = time.perf_counter() - batch_started
    for record in records:
        record["runtime"]["batch_wall_seconds"] = batch_wall_seconds
        record["runtime"]["approximate_group_seconds"] = (
            batch_wall_seconds / len(records)
        )
    return records


def main() -> None:
    args = parse_args()
    source_path = download_and_verify_source()
    selected = scan_and_select(source_path, args.max_groups)
    selected_ids = [item["question_id"] for item in selected]
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError("The selected sample contains duplicate question IDs")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    existing = read_existing_results(RESULT_PATH)
    validate_existing_results(existing, selected)
    pending = [item for item in selected if item["question_id"] not in existing]
    if not pending:
        print(f"All {len(selected):,} selected questions are already complete")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"Loading {EMBEDDING_MODEL_ID} revision={EMBEDDING_MODEL_REVISION} "
        f"from Hugging Face on {device}",
        flush=True,
    )
    embedder = SentenceTransformer(
        EMBEDDING_MODEL_ID,
        revision=EMBEDDING_MODEL_REVISION,
        device=device,
    )

    print(f"Writing {len(pending):,} pending questions to {RESULT_PATH}")
    with RESULT_PATH.open("a", encoding="utf-8") as handle:
        progress = tqdm(
            total=len(pending),
            unit="question",
            desc="Scoring PRM800K",
            dynamic_ncols=True,
        )
        for start in range(0, len(pending), GROUP_BATCH_SIZE):
            batch = pending[start : start + GROUP_BATCH_SIZE]
            records = create_result_records(batch, embedder, device)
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
            seconds_per_question = records[0]["runtime"][
                "approximate_group_seconds"
            ]
            progress.set_postfix(
                seconds_per_question=f"{seconds_per_question:.2f}", refresh=False
            )
            progress.update(len(records))
        progress.close()
    print(f"Completed {len(selected):,} selected PRM800K questions")


if __name__ == "__main__":
    main()
