"""Train grouped OOF LCoT2Tree readers on one tree config."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import entropy
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv, global_mean_pool


EXPERIMENT_ID = "lcot2tree_trace_pairs"
RESULT_SCHEMA_VERSION = "1.0"
SUPPORTED_SUBSETS = (
    "openr1-math",
    "acemath-mixed",
    "opencode-reasoning2",
    "general-agentbench",
)
READERS = ("length-only", "format5", "gatv2")
FORMAT_FEATURES = (
    "final_cue_position",
    "boxed_position",
    "word_entropy",
    "unique_word_ratio",
    "trigram_repeat_ratio",
)
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
OUTER_SEED = 42
OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "experiment_outputs"
    / "exp_lcot2tree_trace_pairs"
)
_WORD_RE = re.compile(r"[A-Za-z]+|\d+|\\[A-Za-z]+")
_FINAL_RE = re.compile(
    r"final answer|the answer is|therefore,? the answer|\u7b54\u6848\u662f|\u6700\u7ec8\u7b54\u6848",
    re.IGNORECASE,
)
_BOXED_RE = re.compile(r"\\boxed\s*\{")


@dataclass
class GraphItem:
    item_index: int
    record_index: int
    group_id: str
    problem_id: str
    label: int
    side: str
    token_count: float
    format5: list[float]
    graph: Data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LCoT2Tree OOF readers.")
    parser.add_argument("--subset", required=True, choices=SUPPORTED_SUBSETS)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--seeds",
        default=",".join(str(seed) for seed in DEFAULT_SEEDS),
        help="Comma-separated training seeds.",
    )
    args = parser.parse_args()
    try:
        args.seeds = tuple(int(value) for value in args.seeds.split(",") if value)
    except ValueError as error:
        parser.error(f"Invalid --seeds: {error}")
    if not args.seeds:
        parser.error("--seeds must contain at least one seed")
    if (
        args.max_epochs <= 0
        or args.batch_size <= 0
        or args.hidden_size <= 0
        or args.patience <= 0
    ):
        parser.error("Epoch, batch, hidden-size, and patience values must be positive")
    if not 0 < args.validation_fraction < 0.5:
        parser.error("--validation-fraction must be between 0 and 0.5")
    return args


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path, subset: str) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Tree file does not exist: {path}")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    signatures: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Malformed JSON at {path}:{line_number}") from error
            if record.get("dataset", {}).get("config") != subset:
                raise ValueError(f"Config mismatch at {path}:{line_number}")
            group_id = record.get("dataset", {}).get("group_id")
            if not group_id or group_id in seen:
                raise ValueError(
                    f"Missing or duplicate group_id at {path}:{line_number}"
                )
            seen.add(group_id)
            signatures.append(record.get("run_signature"))
            records.append(record)
    if not records:
        raise ValueError(f"No tree rows found in {path}")
    if any(signature != signatures[0] for signature in signatures[1:]):
        raise ValueError("Tree file contains multiple run signatures")
    return records


def token_words(text: str) -> list[str]:
    return [token.lower() for token in _WORD_RE.findall(text)]


def trigram_repeat_ratio(words: list[str]) -> float:
    if len(words) < 3:
        return 0.0
    trigrams = [tuple(words[index : index + 3]) for index in range(len(words) - 2)]
    return float(1.0 - len(set(trigrams)) / len(trigrams))


def format_features(trace_text: str) -> dict[str, float]:
    words = token_words(trace_text)
    counts = Counter(words)
    probabilities = np.asarray(list(counts.values()), dtype=np.float64)
    if probabilities.size:
        probabilities /= probabilities.sum()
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
        "word_entropy": float(entropy(probabilities)) if probabilities.size else 0.0,
        "unique_word_ratio": float(len(set(words)) / max(1, len(words))),
        "trigram_repeat_ratio": trigram_repeat_ratio(words),
    }


def graph_from_trace(trace: dict[str, Any], label: int, item_index: int) -> Data:
    tree = trace.get("tree")
    if not tree:
        raise ValueError("Valid trace is missing its tree")
    graph_nodes = tree["graph_nodes_postorder"]
    matrix = np.asarray([node["features"] for node in graph_nodes], dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != 5 or not np.isfinite(matrix).all():
        raise ValueError("Graph must contain finite five-dimensional node features")
    edges = tree["graph_edges"]
    if edges:
        edge_index = torch.tensor(
            [
                [int(edge["source"]) for edge in edges],
                [int(edge["target"]) for edge in edges],
            ],
            dtype=torch.long,
        )
        edge_attr = torch.tensor(
            [[float(edge["edge_feature"])] for edge in edges], dtype=torch.float32
        )
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 1), dtype=torch.float32)
    observed = set(int(value) for value in edge_attr.view(-1).tolist())
    if not observed.issubset({-4, -3, -2, -1, 1, 2, 3, 4}):
        raise ValueError("Graph contains an invalid signed edge feature")
    return Data(
        x=torch.tensor(matrix, dtype=torch.float32),
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor([float(label)], dtype=torch.float32),
        sample_position=torch.tensor([item_index], dtype=torch.long),
    )


def make_items(records: list[dict[str, Any]]) -> tuple[list[GraphItem], list[int]]:
    items: list[GraphItem] = []
    eligible_records: list[int] = []
    for record_index, record in enumerate(records):
        if not (
            record["positive"]["status"] == "ok"
            and record["negative"]["status"] == "ok"
        ):
            continue
        eligible_records.append(record_index)
        for label, side in ((1, "positive"), (0, "negative")):
            trace = record[side]
            feature_dict = format_features(trace["trace_text"])
            item_index = len(items)
            items.append(
                GraphItem(
                    item_index=item_index,
                    record_index=record_index,
                    group_id=record["dataset"]["group_id"],
                    problem_id=record["dataset"]["problem_id"],
                    label=label,
                    side=side,
                    token_count=float(trace["reasoning_token_count"]),
                    format5=[float(feature_dict[name]) for name in FORMAT_FEATURES],
                    graph=graph_from_trace(trace, label, item_index),
                )
            )
    if len(items) != 2 * len(eligible_records):
        raise AssertionError("Eligible groups did not produce complete item pairs")
    return items, eligible_records


def make_fold_map(items: list[GraphItem]) -> tuple[dict[str, int], int]:
    problems = sorted(set(item.problem_id for item in items))
    n_splits = min(5, len(problems))
    if n_splits < 3:
        raise ValueError("At least three valid problem groups are required")
    labels = np.asarray([item.label for item in items], dtype=np.int64)
    groups = np.asarray([item.problem_id for item in items], dtype=object)
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=OUTER_SEED,
    )
    fold_map: dict[str, int] = {}
    seen = np.zeros(len(items), dtype=np.int8)
    dummy = np.zeros((len(items), 1), dtype=np.float32)
    for fold, (train_indices, test_indices) in enumerate(
        splitter.split(dummy, labels, groups=groups)
    ):
        train_groups = set(groups[train_indices])
        test_groups = set(groups[test_indices])
        if train_groups & test_groups:
            raise AssertionError("problem_id leaked across outer folds")
        for problem_id in test_groups:
            previous = fold_map.setdefault(str(problem_id), fold)
            if previous != fold:
                raise AssertionError("One problem_id was assigned to multiple folds")
        seen[test_indices] += 1
    if not np.all(seen == 1) or set(fold_map) != set(problems):
        raise AssertionError("Outer fold assignment is incomplete")
    return fold_map, n_splits


def grouped_logistic_scores(
    items: list[GraphItem], fold_ids: np.ndarray
) -> dict[str, np.ndarray]:
    labels = np.asarray([item.label for item in items], dtype=np.int64)
    groups = np.asarray([item.problem_id for item in items], dtype=object)
    matrices = {
        "length-only": np.asarray(
            [[item.token_count] for item in items], dtype=np.float64
        ),
        "format5": np.asarray([item.format5 for item in items], dtype=np.float64),
    }
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, solver="liblinear", random_state=OUTER_SEED),
    )
    scores: dict[str, np.ndarray] = {}
    for reader, matrix in matrices.items():
        values = np.full(len(items), np.nan, dtype=np.float64)
        for fold in sorted(set(fold_ids.tolist())):
            train_indices = np.flatnonzero(fold_ids != fold)
            test_indices = np.flatnonzero(fold_ids == fold)
            if set(groups[train_indices]) & set(groups[test_indices]):
                raise AssertionError("problem_id leaked in a logistic reader")
            fitted = clone(model)
            fitted.fit(matrix[train_indices], labels[train_indices])
            values[test_indices] = fitted.predict_proba(matrix[test_indices])[:, 1]
        if not np.isfinite(values).all():
            raise AssertionError(f"Reader {reader} has missing OOF scores")
        scores[reader] = values
    return scores


class GraphDataset(torch.utils.data.Dataset):
    def __init__(self, items: list[GraphItem], indices: Sequence[int]) -> None:
        self.items = items
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> Data:
        return self.items[self.indices[index]].graph.clone()


class GATv2Classifier(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.conv1 = GATv2Conv(
            5,
            hidden_size,
            heads=1,
            concat=True,
            dropout=0.0,
            edge_dim=1,
            add_self_loops=True,
            fill_value=0.0,
        )
        self.conv2 = GATv2Conv(
            hidden_size,
            hidden_size,
            heads=1,
            concat=True,
            dropout=0.0,
            edge_dim=1,
            add_self_loops=True,
            fill_value=0.0,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, batch: Data) -> torch.Tensor:
        x = F.relu(self.conv1(batch.x, batch.edge_index, batch.edge_attr))
        x = self.conv2(x, batch.edge_index, batch.edge_attr)
        pooled = global_mean_pool(x, batch.batch)
        return self.classifier(pooled).view(-1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def split_inner_validation(
    items: list[GraphItem],
    outer_train_indices: np.ndarray,
    seed: int,
    validation_fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    groups = np.asarray(
        [items[index].problem_id for index in outer_train_indices], dtype=object
    )
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_fraction,
        random_state=seed,
    )
    train_relative, validation_relative = next(
        splitter.split(np.zeros(len(outer_train_indices)), groups=groups)
    )
    train_indices = outer_train_indices[train_relative]
    validation_indices = outer_train_indices[validation_relative]
    if {items[index].problem_id for index in train_indices} & {
        items[index].problem_id for index in validation_indices
    }:
        raise AssertionError("problem_id leaked across inner split")
    for indices in (train_indices, validation_indices):
        if {items[index].label for index in indices} != {0, 1}:
            raise AssertionError("Inner split must contain both labels")
    return train_indices, validation_indices


def make_loader(
    items: list[GraphItem],
    indices: Sequence[int],
    batch_size: int,
    shuffle: bool,
    workers: int,
) -> DataLoader:
    return DataLoader(
        GraphDataset(items, indices),
        batch_size=min(batch_size, len(indices)),
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    total_loss = 0.0
    correct = 0
    total = 0
    indices: list[int] = []
    scores: list[float] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            targets = batch.y.view(-1)
            total_loss += float(criterion(logits, targets).item())
            probabilities = torch.sigmoid(logits)
            correct += int(((probabilities >= 0.5) == (targets >= 0.5)).sum().item())
            total += len(targets)
            indices.extend(
                int(value) for value in batch.sample_position.view(-1).cpu().tolist()
            )
            scores.extend(float(value) for value in probabilities.cpu().tolist())
    return (
        total_loss / max(1, total),
        correct / max(1, total),
        np.asarray(indices, dtype=np.int64),
        np.asarray(scores, dtype=np.float64),
    )


def train_one_run(
    items: list[GraphItem],
    outer_train_indices: np.ndarray,
    test_indices: np.ndarray,
    fold: int,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    run_seed = seed + fold * 10_000
    set_seed(run_seed)
    train_indices, validation_indices = split_inner_validation(
        items,
        outer_train_indices,
        run_seed,
        args.validation_fraction,
    )
    train_loader = make_loader(
        items, train_indices, args.batch_size, True, args.workers
    )
    validation_loader = make_loader(
        items, validation_indices, args.batch_size, False, args.workers
    )
    test_loader = make_loader(items, test_indices, args.batch_size, False, args.workers)
    model = GATv2Classifier(args.hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    best_state: dict[str, torch.Tensor] | None = None
    best_validation_accuracy = -1.0
    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    epochs_ran = 0
    started = time.perf_counter()
    for epoch in range(1, args.max_epochs + 1):
        epochs_ran = epoch
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = criterion(logits, batch.y.view(-1))
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss at fold={fold}, seed={seed}, epoch={epoch}"
                )
            loss.backward()
            optimizer.step()
        validation_loss, validation_accuracy, _, _ = evaluate(
            model, validation_loader, device
        )
        better = validation_accuracy > best_validation_accuracy + 1e-12
        tied_better_loss = (
            abs(validation_accuracy - best_validation_accuracy) <= 1e-12
            and validation_loss < best_validation_loss
        )
        if better or tied_better_loss:
            best_validation_accuracy = validation_accuracy
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break
    if best_state is None:
        raise RuntimeError("Training did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    test_loss, test_accuracy, item_indices, test_scores = evaluate(
        model, test_loader, device
    )
    metadata = {
        "fold": fold,
        "seed": seed,
        "run_seed": run_seed,
        "best_epoch": best_epoch,
        "epochs_ran": epochs_ran,
        "best_validation_accuracy": best_validation_accuracy,
        "best_validation_loss": best_validation_loss,
        "test_accuracy": test_accuracy,
        "test_loss": test_loss,
        "train_records": len(train_indices),
        "validation_records": len(validation_indices),
        "test_records": len(test_indices),
        "elapsed_seconds": time.perf_counter() - started,
    }
    return item_indices, test_scores, metadata


def grouped_gat_scores(
    items: list[GraphItem],
    fold_ids: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[int, np.ndarray], dict[tuple[int, int], dict[str, Any]]]:
    scores = {
        seed: np.full(len(items), np.nan, dtype=np.float64) for seed in args.seeds
    }
    metadata: dict[tuple[int, int], dict[str, Any]] = {}
    for fold in sorted(set(fold_ids.tolist())):
        outer_train_indices = np.flatnonzero(fold_ids != fold)
        test_indices = np.flatnonzero(fold_ids == fold)
        train_problems = {items[index].problem_id for index in outer_train_indices}
        test_problems = {items[index].problem_id for index in test_indices}
        if train_problems & test_problems:
            raise AssertionError("problem_id leaked into a GAT test fold")
        for seed in args.seeds:
            indices, values, run_metadata = train_one_run(
                items,
                outer_train_indices,
                test_indices,
                fold,
                seed,
                args,
                device,
            )
            if np.isfinite(scores[seed][indices]).any():
                raise AssertionError("Duplicate GAT OOF score")
            scores[seed][indices] = values
            metadata[(fold, seed)] = run_metadata
            print(json.dumps(run_metadata, ensure_ascii=False), flush=True)
    for seed, values in scores.items():
        if not np.isfinite(values).all():
            raise AssertionError(f"Seed {seed} has missing GAT OOF scores")
    return scores, metadata


def publish_results(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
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
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    tree_path = OUTPUT_DIR / f"trees_{args.subset}.jsonl"
    result_path = OUTPUT_DIR / f"results_{args.subset}.jsonl"
    records = read_jsonl(tree_path, args.subset)
    items, eligible_record_indices = make_items(records)
    print(
        f"Loaded {len(records):,} tree pairs; {len(eligible_record_indices):,} are valid for all readers"
    )
    fold_map, n_splits = make_fold_map(items)
    fold_ids = np.asarray([fold_map[item.problem_id] for item in items], dtype=np.int64)
    baseline_scores = grouped_logistic_scores(items, fold_ids)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training GATv2 on {device} with seeds={args.seeds}")
    gat_scores, training_metadata = grouped_gat_scores(items, fold_ids, args, device)
    tree_file_hash = file_sha256(tree_path)

    item_by_record_side = {
        (item.record_index, item.side): item.item_index for item in items
    }
    eligible_set = set(eligible_record_indices)
    output: list[dict[str, Any]] = []
    for record_index, tree_record in enumerate(records):
        base = {
            "result_schema_version": RESULT_SCHEMA_VERSION,
            "experiment_id": EXPERIMENT_ID,
            "dataset": tree_record["dataset"],
            "tree_run_signature": tree_record["run_signature"],
            "experiment_run_signature": {
                "tree_file_sha256": tree_file_hash,
                "outer_cv": "StratifiedGroupKFold",
                "outer_group_key": "problem_id",
                "outer_seed": OUTER_SEED,
                "n_splits": n_splits,
                "inner_validation": "GroupShuffleSplit",
                "validation_fraction": args.validation_fraction,
                "gatv2": {
                    "node_features": 5,
                    "hidden_size": args.hidden_size,
                    "layers": 2,
                    "heads": 1,
                    "self_loops": True,
                    "dropout": 0.0,
                    "global_pool": "mean",
                    "classifier": "linear_batchnorm_relu_linear",
                    "loss": "BCEWithLogitsLoss",
                    "optimizer": "Adam",
                    "learning_rate": args.learning_rate,
                    "batch_size": args.batch_size,
                    "max_epochs": args.max_epochs,
                    "patience": args.patience,
                    "checkpoint_rule": "highest_validation_accuracy_then_lowest_loss",
                    "seeds": list(args.seeds),
                    "node_feature_standardization": False,
                },
                "readers": list(READERS),
            },
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if record_index not in eligible_set:
            reasons = []
            for side in ("positive", "negative"):
                if tree_record[side]["status"] != "ok":
                    reasons.append(f"{side}_{tree_record[side]['status']}")
            base.update(
                {
                    "cv": {
                        "eligible": False,
                        "fold": None,
                        "exclusion_reasons": reasons,
                    },
                    "readers": {reader: None for reader in READERS},
                    "gatv2_training": None,
                }
            )
            output.append(base)
            continue
        positive_index = item_by_record_side[(record_index, "positive")]
        negative_index = item_by_record_side[(record_index, "negative")]
        fold = int(fold_ids[positive_index])
        if fold != int(fold_ids[negative_index]):
            raise AssertionError("Positive and negative traces are in different folds")
        readers: dict[str, Any] = {}
        for reader in ("length-only", "format5"):
            positive_score = float(baseline_scores[reader][positive_index])
            negative_score = float(baseline_scores[reader][negative_index])
            readers[reader] = {
                "positive_score": positive_score,
                "negative_score": negative_score,
                "difference": positive_score - negative_score,
            }
        readers["gatv2"] = {
            "seed_scores": {
                str(seed): {
                    "positive_score": float(gat_scores[seed][positive_index]),
                    "negative_score": float(gat_scores[seed][negative_index]),
                    "difference": float(
                        gat_scores[seed][positive_index]
                        - gat_scores[seed][negative_index]
                    ),
                }
                for seed in args.seeds
            }
        }
        base.update(
            {
                "cv": {
                    "eligible": True,
                    "strategy": "StratifiedGroupKFold",
                    "group_key": "problem_id",
                    "n_splits": n_splits,
                    "fold": fold,
                    "exclusion_reasons": [],
                },
                "readers": readers,
                "gatv2_training": {
                    str(seed): training_metadata[(fold, seed)] for seed in args.seeds
                },
            }
        )
        output.append(base)

    if len(output) != len(records):
        raise AssertionError("Result count does not match tree count")
    problem_folds: dict[str, int] = {}
    for record in output:
        if not record["cv"]["eligible"]:
            continue
        problem_id = record["dataset"]["problem_id"]
        fold = int(record["cv"]["fold"])
        previous = problem_folds.setdefault(problem_id, fold)
        if previous != fold:
            raise AssertionError("One problem_id appears in multiple result folds")
    publish_results(result_path, output)
    print(f"Wrote {len(output):,} OOF result groups to {result_path}")


if __name__ == "__main__":
    main()
