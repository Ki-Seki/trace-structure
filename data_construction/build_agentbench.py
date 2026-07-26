from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset
from huggingface_hub import hf_hub_download


SOURCE_DATASET = "cx-cmu/agent_trajectories"
SOURCE_REVISION = "88e2af82c116a9a57f29be6f21b9924da081c2bd"
BENCHMARKS = ("tau2bench", "swebench", "terminalbench", "mathhay", "search")
HF_REPO_ID = "Ki-Seki/ReasoningTracePairs"
CONFIG_NAME = "general-agentbench"
DATASET_ID = "general_agentbench"
SCHEMA_VERSION = "1.0"
PAIR_SALT = "reasoning-trace-pairs-v1"
GROUP_SALT = "reasoning-trace-groups-v1"
MAX_GROUPS = 10_000
SMOKE_GROUPS = 30
SCRIPT_DIR = Path(__file__).resolve().parent
SOURCE_COLUMNS = (
    "id",
    "benchmark",
    "domain",
    "task_id",
    "source_model",
    "messages",
    "reward",
)
MODEL_IDS = {
    "DeepSeek-R1": "deepseek-r1",
    "DeepSeek-V3.2": "deepseek-v3.2",
    "Gemini-2.5-Flash": "gemini-2.5-flash",
    "Qwen3-235B": "qwen3-235b",
    "Qwen3-Next": "qwen3-next",
}

TRACE_SCHEMA = pa.struct(
    [
        pa.field("trace_id", pa.string(), nullable=False),
        pa.field("trace_text", pa.string(), nullable=False),
    ]
)
GROUP_SCHEMA = pa.schema(
    [
        pa.field("schema_version", pa.string(), nullable=False),
        pa.field("group_id", pa.string(), nullable=False),
        pa.field("dataset_id", pa.string(), nullable=False),
        pa.field("subset", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("problem_id", pa.string(), nullable=False),
        pa.field("problem_text", pa.string(), nullable=False),
        pa.field("model_id", pa.string(), nullable=False),
        pa.field("positive_traces", pa.list_(TRACE_SCHEMA), nullable=False),
        pa.field("negative_traces", pa.list_(TRACE_SCHEMA), nullable=False),
    ]
)
GROUP_KEYS = tuple(field.name for field in GROUP_SCHEMA)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value or "").strip()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def trace_rank(group_id: str, label: str, trace_id: str) -> str:
    return sha256_text("\0".join((PAIR_SALT, group_id, label, trace_id)))


def group_rank(group_id: str) -> str:
    return sha256_text("\0".join((GROUP_SALT, group_id)))


def model_id(value: Any) -> str:
    source = clean_text(value)
    if source in MODEL_IDS:
        return MODEL_IDS[source]
    return re.sub(r"[^a-z0-9.]+", "-", source.lower()).strip("-")


def parse_messages(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    if not isinstance(value, list):
        return []
    return [message for message in value if isinstance(message, dict)]


def render_content(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if value is None:
        return ""
    return canonical_json(value)


def split_problem_and_trace(messages: list[dict[str, Any]]) -> tuple[str, str]:
    first_user = next(
        (index for index, message in enumerate(messages) if message.get("role") == "user"),
        None,
    )
    if first_user is None:
        return "", ""
    problem_text = render_content(messages[first_user].get("content"))
    rendered: list[str] = []
    for message in messages[first_user + 1 :]:
        role = clean_text(message.get("role")).lower() or "unknown"
        name = clean_text(message.get("name"))
        label = role.upper() + (f":{name}" if name else "")
        content = render_content(message.get("content"))
        tool_calls = message.get("tool_calls")
        parts = [f"[{label}]"]
        if content:
            parts.append(content)
        if isinstance(tool_calls, list):
            for call in tool_calls:
                if not isinstance(call, dict):
                    continue
                function = call.get("function") if isinstance(call.get("function"), dict) else {}
                function_name = clean_text(function.get("name")) or "unknown"
                arguments = function.get("arguments")
                parts.append(f"[TOOL_CALL:{function_name}]")
                parts.append(render_content(arguments))
        rendered.append("\n".join(part for part in parts if part))
    return problem_text, "\n\n".join(rendered).strip()


def parse_binary_reward(value: Any) -> str | None:
    if isinstance(value, bool):
        return "positive" if value else "negative"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if float(value) == 1.0:
            return "positive"
        if float(value) == 0.0:
            return "negative"
    return None


def extract_candidate(row: dict[str, Any]) -> dict[str, str] | None:
    benchmark = clean_text(row.get("benchmark")).lower()
    if benchmark not in BENCHMARKS:
        return None
    label = parse_binary_reward(row.get("reward"))
    trace_id = clean_text(row.get("id"))
    task_id = clean_text(row.get("task_id"))
    domain = clean_text(row.get("domain")) or "default"
    canonical_model = model_id(row.get("source_model"))
    messages = parse_messages(row.get("messages"))
    problem_text, trace_text = split_problem_and_trace(messages)
    if (
        label is None
        or not trace_id
        or not task_id
        or not canonical_model
        or not problem_text
        or not trace_text
    ):
        return None
    problem_id = f"{benchmark}:{domain}:{task_id}"
    group_id = f"{DATASET_ID}::{problem_id}::{canonical_model}"
    return {
        "group_id": group_id,
        "group_rank": group_rank(group_id),
        "subset": benchmark,
        "problem_id": problem_id,
        "problem_rank": sha256_text(problem_text),
        "problem_text": problem_text,
        "model_id": canonical_model,
        "label": label,
        "trace_rank": trace_rank(group_id, label, trace_id),
        "trace_id": trace_id,
        "trace_text": trace_text,
    }


def validate_record(record: dict[str, Any]) -> None:
    if tuple(record) != GROUP_KEYS:
        raise ValueError(f"Schema keys differ for {record.get('group_id')!r}")
    if record["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unexpected schema version")
    for key in GROUP_KEYS[1:8]:
        if not isinstance(record[key], str) or not record[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    if record["subset"] == "mcpbench":
        raise ValueError("MCPBench continuous rewards must not be included")
    trace_ids: set[str] = set()
    for key in ("positive_traces", "negative_traces"):
        traces = record[key]
        if not isinstance(traces, list) or len(traces) != 1:
            raise ValueError(f"{key} must contain exactly one trace")
        trace = traces[0]
        if set(trace) != {"trace_id", "trace_text"}:
            raise ValueError(f"Invalid trace object in {key}")
        if not clean_text(trace["trace_id"]) or not clean_text(trace["trace_text"]):
            raise ValueError(f"Empty trace in {key}")
        if trace["trace_id"] in trace_ids:
            raise ValueError("Duplicate trace_id inside a group")
        trace_ids.add(trace["trace_id"])
    if record["positive_traces"][0]["trace_text"] == record["negative_traces"][0]["trace_text"]:
        raise ValueError("Positive and negative traces are identical")


def open_database(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    for stale in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
        stale.unlink(missing_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute(
        "CREATE TABLE candidates ("
        "group_id TEXT PRIMARY KEY, group_rank TEXT NOT NULL, subset TEXT NOT NULL, "
        "problem_id TEXT NOT NULL, problem_rank TEXT NOT NULL, problem_text TEXT NOT NULL, "
        "model_id TEXT NOT NULL, "
        "pos_rank TEXT, pos_id TEXT, pos_text TEXT, neg_rank TEXT, neg_id TEXT, neg_text TEXT)"
    )
    connection.execute(
        "CREATE TABLE groups ("
        "group_id TEXT PRIMARY KEY, group_rank TEXT NOT NULL, record_json TEXT NOT NULL)"
    )
    return connection


def upsert_candidate(connection: sqlite3.Connection, candidate: dict[str, str]) -> bool:
    existing = connection.execute(
        "SELECT subset, problem_id, model_id, problem_rank, problem_text, pos_rank, neg_rank "
        "FROM candidates WHERE group_id = ?",
        (candidate["group_id"],),
    ).fetchone()
    if existing is None:
        values: list[str | None] = [
            candidate["group_id"],
            candidate["group_rank"],
            candidate["subset"],
            candidate["problem_id"],
            candidate["problem_rank"],
            candidate["problem_text"],
            candidate["model_id"],
            None,
            None,
            None,
            None,
            None,
            None,
        ]
        offset = 7 if candidate["label"] == "positive" else 10
        values[offset : offset + 3] = [
            candidate["trace_rank"],
            candidate["trace_id"],
            candidate["trace_text"],
        ]
        connection.execute(
            "INSERT INTO candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", values
        )
        return False

    metadata = tuple(candidate[key] for key in ("subset", "problem_id", "model_id"))
    if existing[:3] != metadata:
        raise ValueError(f"Conflicting metadata for {candidate['group_id']}")
    if candidate["problem_rank"] < existing[3]:
        connection.execute(
            "UPDATE candidates SET problem_rank = ?, problem_text = ? WHERE group_id = ?",
            (candidate["problem_rank"], candidate["problem_text"], candidate["group_id"]),
        )
    was_eligible = existing[5] is not None and existing[6] is not None
    rank_index = 5 if candidate["label"] == "positive" else 6
    current_rank = existing[rank_index]
    if current_rank is None or candidate["trace_rank"] < current_rank:
        prefix = "pos" if candidate["label"] == "positive" else "neg"
        connection.execute(
            f"UPDATE candidates SET {prefix}_rank = ?, {prefix}_id = ?, {prefix}_text = ? "
            "WHERE group_id = ?",
            (
                candidate["trace_rank"],
                candidate["trace_id"],
                candidate["trace_text"],
                candidate["group_id"],
            ),
        )
    is_eligible = connection.execute(
        "SELECT pos_rank IS NOT NULL AND neg_rank IS NOT NULL FROM candidates WHERE group_id = ?",
        (candidate["group_id"],),
    ).fetchone()[0]
    return bool(is_eligible and not was_eligible)


def materialize_groups(connection: sqlite3.Connection, limit: int) -> tuple[int, int]:
    eligible = connection.execute(
        "SELECT COUNT(*) FROM candidates WHERE pos_rank IS NOT NULL AND neg_rank IS NOT NULL"
    ).fetchone()[0]
    identical = 0
    final_count = 0
    cursor = connection.execute(
        "SELECT group_id, group_rank, subset, problem_id, problem_text, model_id, "
        "pos_id, pos_text, neg_id, neg_text FROM candidates "
        "WHERE pos_rank IS NOT NULL AND neg_rank IS NOT NULL ORDER BY group_rank, group_id"
    )
    for row in cursor:
        if final_count >= limit:
            break
        (
            group_id,
            rank,
            subset,
            problem_id,
            problem_text,
            canonical_model,
            pos_id,
            pos_text,
            neg_id,
            neg_text,
        ) = row
        if pos_text == neg_text:
            identical += 1
            continue
        record = {
            "schema_version": SCHEMA_VERSION,
            "group_id": group_id,
            "dataset_id": DATASET_ID,
            "subset": subset,
            "split": "test",
            "problem_id": problem_id,
            "problem_text": problem_text,
            "model_id": canonical_model,
            "positive_traces": [{"trace_id": pos_id, "trace_text": pos_text}],
            "negative_traces": [{"trace_id": neg_id, "trace_text": neg_text}],
        }
        validate_record(record)
        connection.execute(
            "INSERT INTO groups(group_id, group_rank, record_json) VALUES (?, ?, ?)",
            (group_id, rank, json.dumps(record, ensure_ascii=False, separators=(",", ":"))),
        )
        final_count += 1
    connection.commit()
    return int(eligible), identical


def write_groups(connection: sqlite3.Connection, output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.parquet")
    temporary.unlink(missing_ok=True)
    cursor = connection.execute("SELECT record_json FROM groups ORDER BY group_id")
    writer: pq.ParquetWriter | None = None
    count = 0
    try:
        while rows := cursor.fetchmany(32):
            records = [json.loads(row[0]) for row in rows]
            table = pa.Table.from_pylist(records, schema=GROUP_SCHEMA)
            if writer is None:
                writer = pq.ParquetWriter(
                    temporary,
                    GROUP_SCHEMA,
                    compression="zstd",
                    compression_level=9,
                    use_dictionary=True,
                )
            writer.write_table(table)
            count += len(records)
    finally:
        if writer is not None:
            writer.close()
    if count == 0:
        temporary.unlink(missing_ok=True)
        raise ValueError("No valid groups were produced")
    os.replace(temporary, output)
    return count


def validate_output(path: Path, expected_count: int) -> None:
    parquet = pq.ParquetFile(path)
    if not parquet.schema_arrow.equals(GROUP_SCHEMA, check_metadata=False):
        raise ValueError("Parquet schema does not match the public schema")
    count = 0
    previous_group_id = ""
    for batch in parquet.iter_batches(batch_size=32):
        for record in batch.to_pylist():
            validate_record(record)
            if record["group_id"] <= previous_group_id:
                raise ValueError("Output is not strictly sorted by group_id")
            previous_group_id = record["group_id"]
            count += 1
    if count != expected_count:
        raise ValueError(f"Expected {expected_count} rows, found {count}")


def upload_output(path: Path, token: str) -> None:
    dataset = Dataset.from_parquet(str(path))
    dataset.info.description = (
        "Deterministically selected same-task, same-model successful/failed agent "
        "trajectory pairs from General AgentBench. Only native binary benchmarks "
        "are included; MCPBench is excluded. "
        f"Source revision: {SOURCE_REVISION}. Pair salt: {PAIR_SALT}."
    )
    dataset.info.homepage = f"https://huggingface.co/datasets/{SOURCE_DATASET}"
    dataset.info.license = "mit"
    dataset.push_to_hub(
        HF_REPO_ID,
        config_name=CONFIG_NAME,
        split="train",
        private=False,
        token=token,
        max_shard_size="500MB",
    )


def download_benchmark(benchmark: str, token: str) -> tuple[str, str]:
    path = hf_hub_download(
        repo_id=SOURCE_DATASET,
        filename=f"{benchmark}.parquet",
        repo_type="dataset",
        revision=SOURCE_REVISION,
        token=token,
    )
    return benchmark, path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and upload deterministic General AgentBench trace pairs."
    )
    parser.add_argument("--local-only", action="store_true", help="Write local Parquet only.")
    parser.add_argument(
        "--pair-salt",
        default=PAIR_SALT,
        help="Override the trace-selection salt (pair resampling only).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Override the outputs directory (implies --local-only semantics).",
    )
    parser.add_argument("--smoke", action="store_true", help="Build 30 local smoke-test groups.")
    parser.add_argument("--workers", type=int, default=min(5, os.cpu_count() or 1))
    parser.add_argument("--max-groups", type=int, default=MAX_GROUPS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    upload = not args.local_only and not args.smoke
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        raise RuntimeError("AgentBench is gated; set HF_TOKEN in the environment.")
    limit = SMOKE_GROUPS if args.smoke else args.max_groups
    global PAIR_SALT
    if args.pair_salt != PAIR_SALT:
        if not args.local_only:
            raise RuntimeError("--pair-salt requires --local-only")
        PAIR_SALT = args.pair_salt
    output_root = args.output_root or (SCRIPT_DIR / "outputs")
    output = output_root / CONFIG_NAME / ("smoke.parquet" if args.smoke else "train.parquet")
    database_path = SCRIPT_DIR / ".cache" / f"{CONFIG_NAME}{'-smoke' if args.smoke else ''}.sqlite"
    connection = open_database(database_path)
    stats = {"rows_seen": 0, "native_binary_rows": 0, "eligible_groups": 0}
    benchmarks = (BENCHMARKS[0],) if args.smoke else BENCHMARKS

    try:
        with ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(benchmarks)))) as executor:
            downloads = dict(executor.map(lambda name: download_benchmark(name, token), benchmarks))
        stop = False
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
            for benchmark in benchmarks:
                parquet = pq.ParquetFile(downloads[benchmark])
                for batch in parquet.iter_batches(batch_size=64, columns=list(SOURCE_COLUMNS)):
                    rows = batch.to_pylist()
                    stats["rows_seen"] += len(rows)
                    for candidate in executor.map(extract_candidate, rows):
                        if candidate is None:
                            continue
                        stats["native_binary_rows"] += 1
                        if upsert_candidate(connection, candidate):
                            stats["eligible_groups"] += 1
                    connection.commit()
                    if args.smoke and stats["eligible_groups"] >= limit:
                        stop = True
                        break
                if stop:
                    break
        eligible, identical = materialize_groups(connection, limit)
        stats["eligible_groups"] = eligible
        stats["identical_selected_pairs"] = identical
        final_count = write_groups(connection, output)
        validate_output(output, final_count)
    finally:
        connection.close()

    if upload:
        upload_output(output, token)
    database_path.unlink(missing_ok=True)
    result = {
        "dataset_id": DATASET_ID,
        "config": CONFIG_NAME,
        **stats,
        "final_groups": final_count,
        "output": str(output),
        "sha256": sha256_file(output),
        "uploaded": upload,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
