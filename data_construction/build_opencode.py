from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
from itertools import islice
from pathlib import Path
from queue import Queue
from threading import Event
from typing import Any

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, load_dataset
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url


SOURCE_DATASET = "nvidia/OpenCodeReasoning-2"
SOURCE_REVISION = "eadf535931451525f3e5621d0f960c240bc62fd9"
SOURCE_CONFIG = "train"
LANGUAGES = ("python", "cpp")
QUESTION_SOURCES = {
    "taco": (
        "BAAI/TACO",
        "d593ed0a2becbbc952230bb89be09189bf1056dc",
        "parquet",
        "question",
    ),
    "apps": (
        "codeparrot/apps",
        "21e74ddf8de1a21436da12e3e653065c5213e9d1",
        "json",
        "question",
    ),
    "code_contests": (
        "deepmind/code_contests",
        "802411c3010cb00d1b05bad57ca77365a3c699d6",
        "parquet",
        "description",
    ),
}
HF_REPO_ID = "Ki-Seki/ReasoningTracePairs"
CONFIG_NAME = "opencode-reasoning2"
DATASET_ID = "opencode_reasoning_2"
MODEL_ID = "deepseek-r1"
SCHEMA_VERSION = "1.0"
PAIR_SALT = "reasoning-trace-pairs-v1"
GROUP_SALT = "reasoning-trace-groups-v1"
MAX_GROUPS = 10_000
SMOKE_GROUPS = 50
MAX_SHARD_WORKERS = 3
SCRIPT_DIR = Path(__file__).resolve().parent
SOURCE_COLUMNS = (
    "id",
    "question_id",
    "r1_generation",
    "pass_rate",
    "dataset",
    "split",
    "index",
)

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


def parse_binary_pass_rate(value: Any) -> str | None:
    try:
        parsed = Decimal(clean_text(value))
    except (InvalidOperation, ValueError):
        return None
    if not parsed.is_finite():
        return None
    if parsed == Decimal(1):
        return "positive"
    if parsed == Decimal(0):
        return "negative"
    return None


def extract_candidate(language: str, row: dict[str, Any]) -> dict[str, str] | None:
    label = parse_binary_pass_rate(row.get("pass_rate"))
    trace_id = clean_text(row.get("id"))
    question_id = clean_text(row.get("question_id"))
    trace_text = clean_text(row.get("r1_generation"))
    source_dataset = clean_text(row.get("dataset")).lower()
    source_split = clean_text(row.get("split"))
    source_index = clean_text(row.get("index"))
    if (
        label is None
        or not trace_id
        or not question_id
        or not trace_text
        or source_dataset not in QUESTION_SOURCES
        or not source_split
        or not source_index
    ):
        return None
    problem_id = f"{language}:{question_id}"
    group_id = f"{DATASET_ID}::{problem_id}::{MODEL_ID}"
    return {
        "group_id": group_id,
        "group_rank": group_rank(group_id),
        "subset": language,
        "source_split": source_split,
        "problem_id": problem_id,
        "source_dataset": source_dataset,
        "source_index": source_index,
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


def open_database(path: Path, resume: bool = False) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    if resume:
        if not path.exists():
            raise FileNotFoundError(f"Cannot resume because {path} does not exist")
    else:
        for stale in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
            stale.unlink(missing_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS candidates ("
        "group_id TEXT PRIMARY KEY, group_rank TEXT NOT NULL, subset TEXT NOT NULL, "
        "source_split TEXT NOT NULL, problem_id TEXT NOT NULL, source_dataset TEXT NOT NULL, "
        "source_index TEXT NOT NULL, pos_rank TEXT, pos_id TEXT, pos_text TEXT, "
        "neg_rank TEXT, neg_id TEXT, neg_text TEXT)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS groups ("
        "group_id TEXT PRIMARY KEY, group_rank TEXT NOT NULL, record_json TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS shard_progress ("
        "language TEXT NOT NULL, shard_index INTEGER NOT NULL, rows_seen INTEGER NOT NULL, "
        "PRIMARY KEY(language, shard_index))"
    )
    connection.commit()
    return connection


def completed_shards(connection: sqlite3.Connection, language: str) -> set[int]:
    return {
        int(row[0])
        for row in connection.execute(
            "SELECT shard_index FROM shard_progress WHERE language = ?", (language,)
        )
    }


def save_completed_shard(
    connection: sqlite3.Connection, language: str, shard_index: int, rows_seen: int
) -> None:
    connection.execute(
        "INSERT INTO shard_progress(language, shard_index, rows_seen) VALUES (?, ?, ?) "
        "ON CONFLICT(language, shard_index) DO UPDATE SET rows_seen = excluded.rows_seen",
        (language, shard_index, rows_seen),
    )


def scan_stream_shard(
    stream: Any,
    language: str,
    shard_index: int,
    output_queue: Queue,
    stop_event: Event,
) -> None:
    rows_seen = 0
    try:
        if stop_event.is_set():
            return
        iterator = iter(stream)
        while rows := list(islice(iterator, 256)):
            if stop_event.is_set():
                return
            candidates = [
                candidate
                for candidate in (extract_candidate(language, row) for row in rows)
                if candidate is not None
            ]
            rows_seen += len(rows)
            output_queue.put(("batch", shard_index, len(rows), candidates))
        output_queue.put(("done", shard_index, rows_seen, None))
    except BaseException as exc:
        output_queue.put(("error", shard_index, exc, None))
    finally:
        output_queue.put(("finished", shard_index, None, None))


def upsert_candidate(connection: sqlite3.Connection, candidate: dict[str, str]) -> bool:
    existing = connection.execute(
        "SELECT subset, source_split, problem_id, source_dataset, source_index, "
        "pos_rank, neg_rank FROM candidates WHERE group_id = ?",
        (candidate["group_id"],),
    ).fetchone()
    if existing is None:
        values: list[str | None] = [
            candidate["group_id"],
            candidate["group_rank"],
            candidate["subset"],
            candidate["source_split"],
            candidate["problem_id"],
            candidate["source_dataset"],
            candidate["source_index"],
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

    metadata = tuple(candidate[key] for key in (
        "subset", "source_split", "problem_id", "source_dataset", "source_index"
    ))
    if existing[:5] != metadata:
        raise ValueError(f"Conflicting metadata for {candidate['group_id']}")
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


class QuestionResolver:
    def __init__(self) -> None:
        self.api = HfApi()
        self.files: dict[tuple[str, str], list[str]] = {}
        self.layouts: dict[tuple[str, str], list[tuple[str, int, tuple[int, ...]]]] = {}
        self.row_group_cache: dict[tuple[str, int, str], list[Any]] = {}
        self.json_cache: dict[tuple[str, str], list[str]] = {}

    def data_files(self, source_dataset: str, split: str) -> list[str]:
        key = (source_dataset, split)
        if key in self.files:
            return self.files[key]
        source_repo, revision, _, _ = QUESTION_SOURCES[source_dataset]
        files = self.api.list_repo_files(
            source_repo, repo_type="dataset", revision=revision
        )
        if source_dataset == "taco":
            selected = [name for name in files if name.startswith(f"ALL/{split}-") and name.endswith(".parquet")]
        elif source_dataset == "apps":
            selected = [name for name in files if name == f"{split}.jsonl"]
        else:
            selected = [name for name in files if name.startswith(f"data/{split}-") and name.endswith(".parquet")]
        if not selected:
            raise ValueError(f"No source files for {source_dataset}/{split}")
        self.files[key] = [
            hf_hub_url(
                repo_id=source_repo,
                filename=name,
                repo_type="dataset",
                revision=revision,
            )
            for name in sorted(selected)
        ]
        return self.files[key]

    def parquet_layout(
        self, source_dataset: str, split: str
    ) -> list[tuple[str, int, tuple[int, ...]]]:
        key = (source_dataset, split)
        if key in self.layouts:
            return self.layouts[key]
        layout: list[tuple[str, int, tuple[int, ...]]] = []
        start = 0
        for url in self.data_files(source_dataset, split):
            with fsspec.open(url, "rb", client_kwargs={"trust_env": True}) as handle:
                parquet = pq.ParquetFile(handle)
                row_groups = tuple(
                    parquet.metadata.row_group(index).num_rows
                    for index in range(parquet.num_row_groups)
                )
            layout.append((url, start, row_groups))
            start += sum(row_groups)
        self.layouts[key] = layout
        return layout

    def resolve_parquet(
        self, source_dataset: str, split: str, index: int, question_field: str
    ) -> str:
        for url, file_start, row_groups in self.parquet_layout(source_dataset, split):
            file_rows = sum(row_groups)
            if not file_start <= index < file_start + file_rows:
                continue
            local_index = index - file_start
            row_group_start = 0
            for row_group, row_count in enumerate(row_groups):
                if row_group_start <= local_index < row_group_start + row_count:
                    cache_key = (url, row_group, question_field)
                    if cache_key not in self.row_group_cache:
                        with fsspec.open(
                            url, "rb", client_kwargs={"trust_env": True}
                        ) as handle:
                            parquet = pq.ParquetFile(handle)
                            values = parquet.read_row_group(
                                row_group, columns=[question_field]
                            )[question_field].to_pylist()
                        self.row_group_cache[cache_key] = values
                    return clean_text(
                        self.row_group_cache[cache_key][local_index - row_group_start]
                    )
                row_group_start += row_count
        return ""

    def resolve_json(self, source_dataset: str, split: str, index: int) -> str:
        key = (source_dataset, split)
        if key not in self.json_cache:
            source_repo, revision, _, question_field = QUESTION_SOURCES[source_dataset]
            path = hf_hub_download(
                repo_id=source_repo,
                filename=f"{split}.jsonl",
                repo_type="dataset",
                revision=revision,
            )
            questions: list[str] = []
            with Path(path).open("r", encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    questions.append(clean_text(row.get(question_field)))
            self.json_cache[key] = questions
        questions = self.json_cache[key]
        return questions[index] if 0 <= index < len(questions) else ""

    def resolve(self, source_dataset: str, split: str, source_index: str) -> str:
        try:
            index = int(source_index)
        except (TypeError, ValueError):
            return ""
        _, _, file_type, question_field = QUESTION_SOURCES[source_dataset]
        if file_type == "json":
            return self.resolve_json(source_dataset, split, index)
        return self.resolve_parquet(source_dataset, split, index, question_field)


def materialize_groups(
    connection: sqlite3.Connection, resolver: QuestionResolver, limit: int
) -> tuple[int, int, int]:
    connection.execute("DELETE FROM groups")
    eligible = connection.execute(
        "SELECT COUNT(*) FROM candidates WHERE pos_rank IS NOT NULL AND neg_rank IS NOT NULL"
    ).fetchone()[0]
    unresolved = 0
    identical = 0
    final_count = 0
    cursor = connection.execute(
        "SELECT group_id, group_rank, subset, source_split, problem_id, source_dataset, "
        "source_index, pos_id, pos_text, neg_id, neg_text FROM candidates "
        "WHERE pos_rank IS NOT NULL AND neg_rank IS NOT NULL ORDER BY group_rank, group_id"
    )
    for row in cursor:
        if final_count >= limit:
            break
        (
            group_id,
            rank,
            subset,
            source_split,
            problem_id,
            source_dataset,
            source_index,
            pos_id,
            pos_text,
            neg_id,
            neg_text,
        ) = row
        if pos_text == neg_text:
            identical += 1
            continue
        problem_text = resolver.resolve(source_dataset, source_split, source_index)
        if not problem_text:
            unresolved += 1
            continue
        record = {
            "schema_version": SCHEMA_VERSION,
            "group_id": group_id,
            "dataset_id": DATASET_ID,
            "subset": subset,
            "split": source_split,
            "problem_id": problem_id,
            "problem_text": problem_text,
            "model_id": MODEL_ID,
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
    return int(eligible), unresolved, identical


def write_groups(connection: sqlite3.Connection, output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.parquet")
    temporary.unlink(missing_ok=True)
    cursor = connection.execute("SELECT record_json FROM groups ORDER BY group_id")
    writer: pq.ParquetWriter | None = None
    count = 0
    try:
        while rows := cursor.fetchmany(64):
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
        "Deterministically selected same-problem DeepSeek-R1 coding trace pairs "
        "from OpenCodeReasoning-2. Only native pass_rate values exactly equal to "
        "zero or one are retained; QwQ judgements are not used. "
        f"Source revision: {SOURCE_REVISION}. Pair salt: {PAIR_SALT}."
    )
    dataset.info.homepage = f"https://huggingface.co/datasets/{SOURCE_DATASET}"
    dataset.info.license = "cc-by-4.0"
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
        description="Build and upload deterministic OpenCodeReasoning-2 trace pairs."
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
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the existing SQLite cache instead of rebuilding it.",
    )
    parser.add_argument(
        "--start-language",
        choices=LANGUAGES,
        default=LANGUAGES[0],
        help="First source split to scan; non-default values require --resume.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    upload = not args.local_only and not args.smoke
    token = os.environ.get("HF_TOKEN", "")
    if upload and not token:
        raise RuntimeError("Default execution uploads data; set HF_TOKEN in the environment.")
    if args.smoke and args.resume:
        raise ValueError("--resume is not supported together with --smoke")
    if args.start_language != LANGUAGES[0] and not args.resume:
        raise ValueError("A non-default --start-language requires --resume")
    limit = SMOKE_GROUPS if args.smoke else args.max_groups
    global PAIR_SALT
    if args.pair_salt != PAIR_SALT:
        if not args.local_only:
            raise RuntimeError("--pair-salt requires --local-only")
        PAIR_SALT = args.pair_salt
    output_root = args.output_root or (SCRIPT_DIR / "outputs")
    output = output_root / CONFIG_NAME / ("smoke.parquet" if args.smoke else "train.parquet")
    database_path = SCRIPT_DIR / ".cache" / f"{CONFIG_NAME}{'-smoke' if args.smoke else ''}.sqlite"
    connection = open_database(database_path, resume=args.resume)
    stats = {"rows_seen": 0, "native_binary_rows": 0, "eligible_groups": 0}

    try:
        stop = False
        start_index = LANGUAGES.index(args.start_language)
        for language in LANGUAGES[start_index:]:
            stream = load_dataset(
                SOURCE_DATASET,
                SOURCE_CONFIG,
                split=language,
                streaming=True,
                revision=SOURCE_REVISION,
            ).select_columns(list(SOURCE_COLUMNS))

            if args.smoke:
                iterator = iter(stream)
                while rows := list(islice(iterator, 256)):
                    stats["rows_seen"] += len(rows)
                    for row in rows:
                        candidate = extract_candidate(language, row)
                        if candidate is None:
                            continue
                        stats["native_binary_rows"] += 1
                        if upsert_candidate(connection, candidate):
                            stats["eligible_groups"] += 1
                        if stats["eligible_groups"] >= limit:
                            stop = True
                            break
                    connection.commit()
                    if stop:
                        break
                if stop:
                    break
                continue

            source_shards = stream.num_shards
            done_shards = completed_shards(connection, language)
            pending_shards = [
                shard_index
                for shard_index in range(source_shards)
                if shard_index not in done_shards
            ]
            if not pending_shards:
                print(
                    f"All {source_shards} {language} shards are already complete.",
                    file=sys.stderr,
                    flush=True,
                )
                continue

            worker_count = min(max(1, args.workers), MAX_SHARD_WORKERS, len(pending_shards))
            print(
                f"Scanning {len(pending_shards)} pending {language} shards with "
                f"{worker_count} workers.",
                file=sys.stderr,
                flush=True,
            )
            output_queue: Queue = Queue(maxsize=worker_count * 2)
            stop_event = Event()
            completed_now = 0
            finished_workers = 0
            first_error: BaseException | None = None
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = []
                for shard_index in pending_shards:
                    shard_stream = stream.shard(
                        num_shards=source_shards,
                        index=shard_index,
                        contiguous=True,
                    )
                    futures.append(
                        executor.submit(
                            scan_stream_shard,
                            shard_stream,
                            language,
                            shard_index,
                            output_queue,
                            stop_event,
                        )
                    )

                while finished_workers < len(pending_shards):
                    event, shard_index, payload, candidates = output_queue.get()
                    if event == "batch":
                        stats["rows_seen"] += int(payload)
                        stats["native_binary_rows"] += len(candidates)
                        for candidate in candidates:
                            if upsert_candidate(connection, candidate):
                                stats["eligible_groups"] += 1
                        connection.commit()
                    elif event == "done":
                        rows_seen = int(payload)
                        save_completed_shard(connection, language, shard_index, rows_seen)
                        connection.commit()
                        completed_now += 1
                        total_complete = len(done_shards) + completed_now
                        print(
                            f"Completed {language} shard {shard_index + 1}/{source_shards}; "
                            f"{total_complete}/{source_shards} shards are checkpointed.",
                            file=sys.stderr,
                            flush=True,
                        )
                    elif event == "error":
                        if first_error is None:
                            first_error = payload
                            stop_event.set()
                    elif event == "finished":
                        finished_workers += 1
                    else:
                        first_error = RuntimeError(f"Unexpected worker event: {event}")
                        stop_event.set()

                for future in futures:
                    future.result()

            if first_error is not None:
                raise first_error

        resolver = QuestionResolver()
        eligible, unresolved, identical = materialize_groups(connection, resolver, limit)
        stats["eligible_groups"] = eligible
        stats["unresolved_questions"] = unresolved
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
