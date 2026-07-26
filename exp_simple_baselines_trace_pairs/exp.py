"""Fit fixed simple OLS readers with grouped out-of-fold prediction."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Dataset, load_dataset
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerBase


EXPERIMENT_ID = "simple_baselines_trace_pairs"
RESULT_SCHEMA_VERSION = "1.1"
DATASET_ID = "Ki-Seki/ReasoningTracePairs"
DATASET_REVISION = "74408dea2b9f5adcafe6192ee6fa129a8c3bb617"
DATASET_SNAPSHOT_ENV = "REASONING_TRACE_PAIRS_SNAPSHOT"
TOKENIZER_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"
TOKENIZER_REVISION = "711ad2e"
SUPPORTED_SUBSETS = (
    "openr1-math",
    "acemath-mixed",
    "opencode-reasoning2",
    "general-agentbench",
)
RANDOM_SEED = 42
N_SPLITS = 5
GROUP_BATCH_SIZE = 8
OUTPUT_DIR = Path(
    os.environ.get(
        "SIMPLE_BASELINES_OUTPUT_DIR",
        str(
            Path(__file__).resolve().parents[1]
            / "experiment_outputs"
            / "exp_simple_baselines_trace_pairs"
        ),
    )
)

LENGTH_ONLY_FEATURES = ("reasoning_token_count",)
LENGTH4_FEATURES = (
    "reasoning_chars",
    "reasoning_words",
    "step_count",
    "avg_step_chars",
)
FORMAT5_FEATURES = (
    "final_cue_position",
    "boxed_position",
    "word_entropy",
    "unique_word_ratio",
    "trigram_repeat_ratio",
)
READER_FEATURES = {
    "length-only": LENGTH_ONLY_FEATURES,
    "length4": LENGTH4_FEATURES,
    "format5": FORMAT5_FEATURES,
}
FEATURE_DESCRIPTIONS = {
    "reasoning_token_count": "Qwen tokenizer count over the extracted reasoning text.",
    "reasoning_chars": "Unicode character count of the extracted reasoning text.",
    "reasoning_words": "Word-token count of the extracted reasoning text.",
    "step_count": "Step count under the fixed TDA segmentation rule.",
    "avg_step_chars": "Reasoning character count divided by step count.",
    "final_cue_position": "Last final-answer cue offset divided by trace length, or -1.",
    "boxed_position": "Last LaTeX boxed cue offset divided by trace length, or -1.",
    "word_entropy": "Natural-log entropy of the empirical word-token distribution.",
    "unique_word_ratio": "Unique word tokens divided by all word tokens.",
    "trigram_repeat_ratio": "One minus unique word trigrams divided by all trigrams.",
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
        description="Run fixed simple grouped OOF OLS readers on one dataset config."
    )
    parser.add_argument("--subset", required=True, choices=SUPPORTED_SUBSETS)
    parser.add_argument(
        "--max-groups",
        type=int,
        default=2000,
        help="Maximum selected groups; zero processes the complete config.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.max_groups < 0:
        parser.error("--max-groups must be zero or a positive integer")
    return args


def validate_dataset_row(row: dict[str, Any]) -> None:
    required = {
        "schema_version",
        "group_id",
        "dataset_id",
        "subset",
        "split",
        "problem_id",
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


def load_config(subset: str) -> Dataset:
    snapshot_value = os.environ.get(DATASET_SNAPSHOT_ENV)
    if snapshot_value:
        snapshot = Path(snapshot_value).expanduser().resolve()
        data_files = sorted((snapshot / subset).glob("*.parquet"))
        if not data_files:
            raise FileNotFoundError(
                f"No Parquet files found for {subset} under {snapshot}"
            )
        print(f"Using {len(data_files)} local Parquet file(s) from {snapshot}")
        return load_dataset(
            "parquet",
            data_files={"train": [str(path) for path in data_files]},
            split="train",
        )
    print(f"Loading {DATASET_ID} config={subset} revision={DATASET_REVISION}")
    return load_dataset(
        DATASET_ID,
        subset,
        split="train",
        revision=DATASET_REVISION,
    )


def load_tokenizer() -> PreTrainedTokenizerBase:
    common = {
        "revision": TOKENIZER_REVISION,
        "trust_remote_code": False,
        "use_fast": True,
    }
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            TOKENIZER_ID,
            local_files_only=True,
            **common,
        )
        # Tokenization only; long traces are never passed to the language model.
        tokenizer.model_max_length = int(1e30)
        print("Loaded the tokenizer from the local Hugging Face cache")
        return tokenizer
    except OSError:
        print("Tokenizer cache is incomplete; downloading from Hugging Face")
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, **common)
        tokenizer.model_max_length = int(1e30)
        return tokenizer


def select_groups(dataset: Dataset, max_groups: int) -> Dataset:
    selected_count = len(dataset) if max_groups == 0 else min(max_groups, len(dataset))
    return dataset.shuffle(seed=RANDOM_SEED).select(range(selected_count))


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


def word_entropy(words: list[str]) -> float:
    if not words:
        return 0.0
    counts = np.asarray(list(Counter(words).values()), dtype=np.float64)
    probabilities = counts / counts.sum()
    return float(-np.sum(probabilities * np.log(probabilities)))


def trigram_repeat_ratio(words: list[str]) -> float:
    if len(words) < 3:
        return 0.0
    trigrams = [tuple(words[index : index + 3]) for index in range(len(words) - 2)]
    return float(1.0 - len(set(trigrams)) / len(trigrams))


def length4_features(reasoning_text: str, steps: list[str]) -> dict[str, float]:
    chars = len(reasoning_text)
    return {
        "reasoning_chars": float(chars),
        "reasoning_words": float(len(token_words(reasoning_text))),
        "step_count": float(len(steps)),
        "avg_step_chars": float(chars / max(1, len(steps))),
    }


def format5_features(trace_text: str) -> dict[str, float]:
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
        "word_entropy": word_entropy(words),
        "unique_word_ratio": float(len(set(words)) / max(1, len(words))),
        "trigram_repeat_ratio": trigram_repeat_ratio(words),
    }


def tokenize_lengths(
    tokenizer: PreTrainedTokenizerBase, texts: list[str]
) -> list[int]:
    encoded = tokenizer(
        texts,
        add_special_tokens=False,
        truncation=False,
        padding=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    return [len(token_ids) for token_ids in encoded["input_ids"]]


def prepare_records(
    selected: Dataset,
    subset: str,
    tokenizer: PreTrainedTokenizerBase,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_groups: set[str] = set()
    progress = tqdm(total=len(selected), desc=f"Simple baselines {subset}", unit="group")
    for start in range(0, len(selected), GROUP_BATCH_SIZE):
        stop = min(start + GROUP_BATCH_SIZE, len(selected))
        rows = [dict(selected[index]) for index in range(start, stop)]
        prepared: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
        reasoning_texts: list[str] = []
        for row in rows:
            validate_dataset_row(row)
            group_id = row["group_id"]
            if group_id in seen_groups:
                raise ValueError(f"Duplicate group_id: {group_id}")
            seen_groups.add(group_id)
            sides: list[dict[str, Any]] = []
            for field in ("positive_traces", "negative_traces"):
                trace = row[field][0]
                reasoning_text, extraction_mode = extract_reasoning_text(
                    trace["trace_text"]
                )
                steps = extract_steps(reasoning_text)
                reasoning_texts.append(reasoning_text)
                sides.append(
                    {
                        "trace_id": trace["trace_id"],
                        "extraction_mode": extraction_mode,
                        "features": {
                            "length4": length4_features(reasoning_text, steps),
                            "format5": format5_features(trace["trace_text"]),
                        },
                    }
                )
            prepared.append((row, sides))
        token_lengths = tokenize_lengths(tokenizer, reasoning_texts)
        if len(token_lengths) != 2 * len(prepared):
            raise AssertionError("Tokenizer did not return one length per trace")
        for index, (row, sides) in enumerate(prepared):
            for side_index, side in enumerate(sides):
                side["features"]["length-only"] = {
                    "reasoning_token_count": float(
                        token_lengths[2 * index + side_index]
                    )
                }
            records.append(
                {
                    "dataset_config": subset,
                    "group_id": row["group_id"],
                    "problem_id": row["problem_id"],
                    "source_subset": row["subset"],
                    "model_id": row["model_id"],
                    "positive": sides[0],
                    "negative": sides[1],
                }
            )
        progress.update(len(rows))
    progress.close()
    return records


def feature_vector(record: dict[str, Any], side: str, reader: str) -> list[float]:
    return [
        float(record[side]["features"][reader][name])
        for name in READER_FEATURES[reader]
    ]


def add_grouped_oof(records: list[dict[str, Any]]) -> dict[str, Any]:
    labels = np.asarray([label for _ in records for label in (1, 0)], dtype=np.int64)
    problem_ids = np.asarray(
        [record["problem_id"] for record in records for _ in range(2)],
        dtype=object,
    )
    unique_problems = np.unique(problem_ids)
    n_splits = min(N_SPLITS, len(unique_problems))
    if n_splits < 2:
        raise ValueError("At least two unique problem_id values are required for OOF")
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    dummy = np.zeros((len(labels), 1), dtype=np.float64)
    fold_ids = np.full(len(labels), -1, dtype=np.int64)
    fold_indices: list[tuple[np.ndarray, np.ndarray]] = []
    fold_details: list[dict[str, int]] = []
    for fold, (train_index, test_index) in enumerate(
        splitter.split(dummy, labels, groups=problem_ids)
    ):
        train_problems = set(problem_ids[train_index])
        test_problems = set(problem_ids[test_index])
        if train_problems & test_problems:
            raise AssertionError("problem_id leaked across OOF train and test folds")
        fold_ids[test_index] = fold
        fold_indices.append((train_index, test_index))
        fold_details.append(
            {
                "fold": fold,
                "train_traces": int(len(train_index)),
                "test_traces": int(len(test_index)),
                "train_problems": len(train_problems),
                "test_problems": len(test_problems),
            }
        )
    if np.any(fold_ids < 0):
        raise AssertionError("OOF fold assignment is incomplete")
    scores_by_reader: dict[str, np.ndarray] = {}
    for reader in READER_FEATURES:
        matrix = np.asarray(
            [
                feature_vector(record, side, reader)
                for record in records
                for side in ("positive", "negative")
            ],
            dtype=np.float64,
        )
        if not np.isfinite(matrix).all():
            raise AssertionError(f"Reader {reader} contains non-finite features")
        scores = np.full(len(labels), np.nan, dtype=np.float64)
        for train_index, test_index in fold_indices:
            model = make_pipeline(StandardScaler(), LinearRegression())
            model.fit(matrix[train_index], labels[train_index])
            scores[test_index] = model.predict(matrix[test_index])
        if not np.isfinite(scores).all():
            raise AssertionError(f"Reader {reader} produced incomplete OOF scores")
        scores_by_reader[reader] = scores
    problem_folds: dict[str, int] = {}
    for problem_id, fold in zip(problem_ids, fold_ids):
        previous = problem_folds.setdefault(str(problem_id), int(fold))
        if previous != int(fold):
            raise AssertionError("One problem_id was assigned to multiple folds")
    for index, record in enumerate(records):
        positive_index = 2 * index
        negative_index = positive_index + 1
        fold = int(fold_ids[positive_index])
        if fold != int(fold_ids[negative_index]):
            raise AssertionError("Positive and negative traces are in different folds")
        record["fold"] = fold
        record["positive"]["oof_scores"] = {
            reader: float(scores[positive_index])
            for reader, scores in scores_by_reader.items()
        }
        record["negative"]["oof_scores"] = {
            reader: float(scores[negative_index])
            for reader, scores in scores_by_reader.items()
        }
    return {
        "strategy": "StratifiedGroupKFold",
        "group_key": "problem_id",
        "n_splits": n_splits,
        "shuffle": True,
        "random_state": RANDOM_SEED,
        "folds": fold_details,
    }


def package_versions() -> dict[str, str]:
    return {
        name: version(name)
        for name in ("datasets", "numpy", "scikit-learn", "tqdm", "transformers")
    }


def write_results(
    path: Path,
    subset: str,
    max_groups: int,
    source_count: int,
    records: list[dict[str, Any]],
    cv: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    header = {
        "record_type": "run_metadata",
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "repo_id": DATASET_ID,
            "revision": DATASET_REVISION,
            "config": subset,
            "source_group_count": source_count,
            "selected_group_count": len(records),
            "max_groups": max_groups,
            "selection_seed": RANDOM_SEED,
        },
        "tokenizer": {"repo_id": TOKENIZER_ID, "revision": TOKENIZER_REVISION},
        "readers": {
            reader: {
                "features": list(features),
                "feature_descriptions": {
                    name: FEATURE_DESCRIPTIONS[name] for name in features
                },
                "model": "StandardScaler plus ordinary least squares",
            }
            for reader, features in READER_FEATURES.items()
        },
        "segmentation": {
            "reasoning_extraction": "complete think tag or bracket block, else full trace",
            "length4_steps": "non-empty lines split after period plus whitespace after fixed cleanup",
        },
        "cv": cv,
        "package_versions": package_versions(),
    }
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(header, ensure_ascii=False, sort_keys=True) + "\n")
        for record in records:
            output = {"record_type": "pair_prediction", **record}
            handle.write(json.dumps(output, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    output_path = OUTPUT_DIR / f"results_{args.subset}.jsonl"
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{output_path} already exists; use --overwrite to replace it"
        )
    tokenizer = load_tokenizer()
    dataset = load_config(args.subset)
    selected = select_groups(dataset, args.max_groups)
    print(f"Selected {len(selected):,} of {len(dataset):,} groups for {args.subset}")
    records = prepare_records(selected, args.subset, tokenizer)
    cv = add_grouped_oof(records)
    write_results(
        output_path,
        args.subset,
        args.max_groups,
        len(dataset),
        records,
        cv,
    )
    print(f"Wrote {len(records):,} grouped OOF predictions to {output_path}")


if __name__ == "__main__":
    main()
