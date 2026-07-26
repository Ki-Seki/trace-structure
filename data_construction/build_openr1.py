from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, load_dataset


SOURCE_DATASET = "open-r1/OpenR1-Math-220k"
SOURCE_REVISION = "e4e141ec9dea9f8326f4d347be56105859b2bd68"
SOURCE_SPLIT = "train"
HF_REPO_ID = "Ki-Seki/ReasoningTracePairs"
CONFIG_NAME = "openr1-math"
DATASET_ID = "openr1_math_220k"
MODEL_ID = "deepseek-r1"
SCHEMA_VERSION = "1.0"
PAIR_SALT = "reasoning-trace-pairs-v1"
GROUP_SALT = "reasoning-trace-groups-v1"
MAX_GROUPS = 10_000
SMOKE_GROUPS = 50
SCRIPT_DIR = Path(__file__).resolve().parent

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


def trace_rank(group_id: str, label: str, trace_id: str) -> str:
    return sha256_text("\0".join((PAIR_SALT, group_id, label, trace_id)))


def group_rank(group_id: str) -> str:
    return sha256_text("\0".join((GROUP_SALT, group_id)))


def select_trace(
    group_id: str, label: str, traces: Iterable[dict[str, str]]
) -> dict[str, str] | None:
    unique: dict[str, dict[str, str]] = {}
    for trace in traces:
        trace_id = clean_text(trace.get("trace_id"))
        trace_text = clean_text(trace.get("trace_text"))
        if trace_id and trace_text:
            unique.setdefault(trace_id, {"trace_id": trace_id, "trace_text": trace_text})
    if not unique:
        return None
    return min(
        unique.values(),
        key=lambda trace: (trace_rank(group_id, label, trace["trace_id"]), trace["trace_id"]),
    )


def make_record(row: dict[str, Any]) -> dict[str, Any] | None:
    problem_text = clean_text(row.get("problem"))
    source = clean_text(row.get("source")) or "unknown"
    generations = row.get("generations") or []
    labels = row.get("correctness_math_verify") or []
    if not problem_text or len(generations) != len(labels):
        return None

    problem_id = f"{source}:{sha256_text(problem_text)[:20]}"
    group_id = f"{DATASET_ID}::{problem_id}::{MODEL_ID}"
    positives: list[dict[str, str]] = []
    negatives: list[dict[str, str]] = []
    for index, (generation, label) in enumerate(zip(generations, labels, strict=True)):
        if not isinstance(label, bool):
            continue
        trace_text = clean_text(generation)
        if not trace_text:
            continue
        trace = {
            "trace_id": (
                f"{problem_id}:generation-{index:02d}:"
                f"{sha256_text(trace_text)[:16]}"
            ),
            "trace_text": trace_text,
        }
        (positives if label else negatives).append(trace)

    positive = select_trace(group_id, "positive", positives)
    negative = select_trace(group_id, "negative", negatives)
    if positive is None or negative is None or positive["trace_text"] == negative["trace_text"]:
        return None
    return {
        "schema_version": SCHEMA_VERSION,
        "group_id": group_id,
        "dataset_id": DATASET_ID,
        "subset": source,
        "split": SOURCE_SPLIT,
        "problem_id": problem_id,
        "problem_text": problem_text,
        "model_id": MODEL_ID,
        "positive_traces": [positive],
        "negative_traces": [negative],
    }


def validate_record(record: dict[str, Any]) -> None:
    if tuple(record) != GROUP_KEYS:
        raise ValueError(f"Schema keys differ for {record.get('group_id')!r}")
    if record["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unexpected schema version")
    for key in GROUP_KEYS[1:8]:
        if not isinstance(record[key], str) or not record[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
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
        "CREATE TABLE groups ("
        "group_id TEXT PRIMARY KEY, group_rank TEXT NOT NULL, record_json TEXT NOT NULL)"
    )
    return connection


def insert_record(connection: sqlite3.Connection, record: dict[str, Any]) -> bool:
    validate_record(record)
    payload = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    existing = connection.execute(
        "SELECT record_json FROM groups WHERE group_id = ?", (record["group_id"],)
    ).fetchone()
    if existing is not None:
        current = json.loads(existing[0])
        metadata_keys = (
            "dataset_id",
            "subset",
            "split",
            "problem_id",
            "problem_text",
            "model_id",
        )
        if any(current[key] != record[key] for key in metadata_keys):
            raise ValueError(f"Conflicting duplicate group_id: {record['group_id']}")
        for key, label in (
            ("positive_traces", "positive"),
            ("negative_traces", "negative"),
        ):
            selected = select_trace(
                record["group_id"], label, current[key] + record[key]
            )
            if selected is None:
                raise ValueError(f"Could not merge duplicate group: {record['group_id']}")
            current[key] = [selected]
        validate_record(current)
        connection.execute(
            "UPDATE groups SET record_json = ? WHERE group_id = ?",
            (
                json.dumps(current, ensure_ascii=False, separators=(",", ":")),
                record["group_id"],
            ),
        )
        return False
    connection.execute(
        "INSERT INTO groups(group_id, group_rank, record_json) VALUES (?, ?, ?)",
        (record["group_id"], group_rank(record["group_id"]), payload),
    )
    return True


def write_selected(connection: sqlite3.Connection, output: Path, limit: int) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.parquet")
    temporary.unlink(missing_ok=True)
    connection.execute("DROP TABLE IF EXISTS selected")
    connection.execute(
        "CREATE TEMP TABLE selected AS "
        "SELECT group_id FROM groups ORDER BY group_rank, group_id LIMIT ?",
        (limit,),
    )
    cursor = connection.execute(
        "SELECT groups.record_json FROM groups JOIN selected USING(group_id) "
        "ORDER BY groups.group_id"
    )
    writer: pq.ParquetWriter | None = None
    count = 0
    try:
        while rows := cursor.fetchmany(64):
            records = [json.loads(row[0]) for row in rows]
            for record in records:
                validate_record(record)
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
    for batch in parquet.iter_batches(batch_size=64):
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
        "Deterministically selected same-problem DeepSeek-R1 positive/negative "
        f"reasoning trace pairs from {SOURCE_DATASET} at revision {SOURCE_REVISION}. "
        f"Pair salt: {PAIR_SALT}."
    )
    dataset.info.homepage = f"https://huggingface.co/datasets/{SOURCE_DATASET}"
    dataset.info.license = "apache-2.0"
    dataset.push_to_hub(
        HF_REPO_ID,
        config_name=CONFIG_NAME,
        split="train",
        private=False,
        token=token,
        max_shard_size="500MB",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and upload deterministic OpenR1 positive/negative trace pairs."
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
    parser.add_argument("--smoke", action="store_true", help="Build 50 local smoke-test groups.")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--max-groups", type=int, default=MAX_GROUPS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    upload = not args.local_only and not args.smoke
    token = os.environ.get("HF_TOKEN", "")
    if upload and not token:
        raise RuntimeError("Default execution uploads data; set HF_TOKEN in the environment.")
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
    stats = {"rows_seen": 0, "eligible_groups": 0, "duplicate_groups": 0}

    try:
        dataset = load_dataset(
            SOURCE_DATASET,
            split=SOURCE_SPLIT,
            revision=SOURCE_REVISION,
        ).select_columns(
            ["problem", "source", "generations", "correctness_math_verify"]
        )
        iterator = iter(dataset)
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
            while rows := list(islice(iterator, 128)):
                stats["rows_seen"] += len(rows)
                for record in executor.map(make_record, rows):
                    if record is None:
                        continue
                    if insert_record(connection, record):
                        stats["eligible_groups"] += 1
                    else:
                        stats["duplicate_groups"] += 1
                connection.commit()
                if args.smoke and stats["eligible_groups"] >= limit:
                    break
        final_count = write_selected(connection, output, limit)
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
