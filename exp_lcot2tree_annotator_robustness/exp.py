"""Retrain the LCoT2Tree GATv2 readers and score annotator-swapped trees.

Three questions are answered in one pass over the published OpenR1 trees:

1. Reproduction. Retraining the exact grouped out-of-fold GATv2 pipeline on
   the published DeepSeek trees must reproduce the published out-of-fold
   scores. Agreement is reported as score correlation and pairwise-accuracy
   deltas against ``exp_lcot2tree_trace_pairs/results_openr1-math.jsonl``.
2. Annotator swap. Every retrained fold model additionally scores the
   GPT-5.4 re-annotations of the deterministic leading subset, so the reader
   is held fixed and only the semantic-tree input changes. If annotator
   strength were the audit's bottleneck, the stronger annotator's trees
   should be easier to rank.
3. Structural agreement. Tree-shape statistics are compared per trace
   between the two annotators.

The training code below is copied unchanged from
``exp_lcot2tree_trace_pairs/exp.py``; the only additions are the swap-scoring
hooks and the reproduction comparison.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv, global_mean_pool


EXPERIMENT_ID = "lcot2tree_annotator_robustness"
RESULT_SCHEMA_VERSION = "1.0"
SUBSET = "openr1-math"
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
OUTER_SEED = 42
REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DIR = REPO_ROOT / "experiment_outputs" / "exp_lcot2tree_trace_pairs"
REFERENCE_TREES_PATH = REFERENCE_DIR / f"trees_{SUBSET}.jsonl"
REFERENCE_RESULTS_PATH = REFERENCE_DIR / f"results_{SUBSET}.jsonl"
OUTPUT_DIR = (
    REPO_ROOT / "experiment_outputs" / "exp_lcot2tree_annotator_robustness"
)
SWAPPED_TREES_PATH = OUTPUT_DIR / f"trees_gpt54_{SUBSET}.jsonl"
RESULT_PATH = OUTPUT_DIR / f"results_{SUBSET}.jsonl"


@dataclass
class GraphItem:
    item_index: int
    group_id: str
    problem_id: str
    label: int
    side: str
    graph: Data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retrain GATv2 readers and score annotator-swapped trees."
    )
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument(
        "--seeds",
        default=",".join(str(seed) for seed in DEFAULT_SEEDS),
        help="Comma-separated training seeds.",
    )
    args = parser.parse_args()
    args.seeds = tuple(int(value) for value in args.seeds.split(",") if value)
    if not args.seeds:
        parser.error("--seeds must contain at least one seed")
    return args


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"No rows found in {path}")
    return records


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
    return Data(
        x=torch.tensor(matrix, dtype=torch.float32),
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor([float(label)], dtype=torch.float32),
        sample_position=torch.tensor([item_index], dtype=torch.long),
    )


def make_items(records: list[dict[str, Any]]) -> list[GraphItem]:
    items: list[GraphItem] = []
    for record in records:
        if not (
            record["positive"]["status"] == "ok"
            and record["negative"]["status"] == "ok"
        ):
            continue
        for label, side in ((1, "positive"), (0, "negative")):
            item_index = len(items)
            items.append(
                GraphItem(
                    item_index=item_index,
                    group_id=record["dataset"]["group_id"],
                    problem_id=record["dataset"]["problem_id"],
                    label=label,
                    side=side,
                    graph=graph_from_trace(record[side], label, item_index),
                )
            )
    return items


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
    dummy = np.zeros((len(items), 1), dtype=np.float32)
    for fold, (_, test_indices) in enumerate(
        splitter.split(dummy, labels, groups=groups)
    ):
        for problem_id in set(groups[test_indices]):
            previous = fold_map.setdefault(str(problem_id), fold)
            if previous != fold:
                raise AssertionError("One problem_id was assigned to multiple folds")
    if set(fold_map) != set(problems):
        raise AssertionError("Outer fold assignment is incomplete")
    return fold_map, n_splits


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
    return (
        outer_train_indices[train_relative],
        outer_train_indices[validation_relative],
    )


def make_loader(
    items: list[GraphItem],
    indices: Sequence[int],
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        GraphDataset(items, indices),
        batch_size=min(batch_size, len(indices)),
        shuffle=shuffle,
        num_workers=0,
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
) -> tuple[nn.Module, np.ndarray, np.ndarray, dict[str, Any]]:
    run_seed = seed + fold * 10_000
    set_seed(run_seed)
    train_indices, validation_indices = split_inner_validation(
        items, outer_train_indices, run_seed, args.validation_fraction
    )
    train_loader = make_loader(items, train_indices, args.batch_size, True)
    validation_loader = make_loader(items, validation_indices, args.batch_size, False)
    test_loader = make_loader(items, test_indices, args.batch_size, False)
    model = GATv2Classifier(args.hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    best_state: dict[str, torch.Tensor] | None = None
    best_validation_accuracy = -1.0
    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    started = time.perf_counter()
    for epoch in range(1, args.max_epochs + 1):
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
    _, _, item_indices, test_scores = evaluate(model, test_loader, device)
    metadata = {
        "fold": fold,
        "seed": seed,
        "run_seed": run_seed,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_validation_accuracy,
        "elapsed_seconds": time.perf_counter() - started,
    }
    return model, item_indices, test_scores, metadata


def main() -> None:
    args = parse_args()
    reference_trees = read_jsonl(REFERENCE_TREES_PATH)
    swapped_trees = read_jsonl(SWAPPED_TREES_PATH)
    swapped_by_group = {
        record["dataset"]["group_id"]: record for record in swapped_trees
    }
    print(
        f"Loaded {len(reference_trees):,} reference groups and "
        f"{len(swapped_trees):,} annotator-swapped groups"
    )

    items = make_items(reference_trees)
    fold_map, n_splits = make_fold_map(items)
    fold_ids = np.asarray(
        [fold_map[item.problem_id] for item in items], dtype=np.int64
    )

    swapped_items = make_items(swapped_trees)
    swapped_fold_ids = np.asarray(
        [fold_map.get(item.problem_id, -1) for item in swapped_items],
        dtype=np.int64,
    )
    if np.any(swapped_fold_ids < 0):
        # A swapped pair can only be scored out-of-fold if its problem also
        # produced a valid reference pair; anything else is reported unscored.
        unscored = int(np.sum(swapped_fold_ids < 0))
        print(f"{unscored} swapped items lack a reference fold and stay unscored")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training GATv2 on {device} with seeds={args.seeds}")
    reference_scores = {
        seed: np.full(len(items), np.nan, dtype=np.float64) for seed in args.seeds
    }
    swapped_scores = {
        seed: np.full(len(swapped_items), np.nan, dtype=np.float64)
        for seed in args.seeds
    }
    training_metadata: list[dict[str, Any]] = []
    for fold in sorted(set(fold_ids.tolist())):
        outer_train_indices = np.flatnonzero(fold_ids != fold)
        test_indices = np.flatnonzero(fold_ids == fold)
        swapped_test = np.flatnonzero(swapped_fold_ids == fold)
        for seed in args.seeds:
            model, indices, values, metadata = train_one_run(
                items, outer_train_indices, test_indices, fold, seed, args, device
            )
            reference_scores[seed][indices] = values
            if swapped_test.size:
                _, _, swap_indices, swap_values = evaluate(
                    model,
                    make_loader(swapped_items, swapped_test, args.batch_size, False),
                    device,
                )
                swapped_scores[seed][swap_indices] = swap_values
            training_metadata.append(metadata)
            print(json.dumps(metadata, ensure_ascii=False), flush=True)
    for seed, values in reference_scores.items():
        if not np.isfinite(values).all():
            raise AssertionError(f"Seed {seed} has missing reference OOF scores")

    # Reproduction comparison against the published out-of-fold scores.
    published: dict[tuple[str, str, str], float] = {}
    for record in read_jsonl(REFERENCE_RESULTS_PATH):
        if not record["cv"]["eligible"]:
            continue
        for seed, entry in record["readers"]["gatv2"]["seed_scores"].items():
            group_id = record["dataset"]["group_id"]
            published[(group_id, "positive", seed)] = entry["positive_score"]
            published[(group_id, "negative", seed)] = entry["negative_score"]
    matched_pairs: dict[str, dict[str, dict[str, float]]] = {}
    for item in items:
        matched_pairs.setdefault(item.group_id, {})[item.side] = {
            str(seed): float(reference_scores[seed][item.item_index])
            for seed in args.seeds
        }
    retrained_diffs: list[float] = []
    published_diffs: list[float] = []
    for group_id, sides in matched_pairs.items():
        for seed in (str(s) for s in args.seeds):
            key_positive = (group_id, "positive", seed)
            if key_positive not in published:
                continue
            retrained_diffs.append(
                sides["positive"][seed] - sides["negative"][seed]
            )
            published_diffs.append(
                published[(group_id, "positive", seed)]
                - published[(group_id, "negative", seed)]
            )
    retrained_array = np.asarray(retrained_diffs)
    published_array = np.asarray(published_diffs)
    reproduction = {
        "compared_pair_seed_combinations": int(retrained_array.size),
        "published_strict_pairwise_accuracy": float(
            np.mean(published_array > 1e-12)
        ),
        "retrained_strict_pairwise_accuracy": float(
            np.mean(retrained_array > 1e-12)
        ),
        "sign_agreement_rate": float(
            np.mean(np.sign(published_array) == np.sign(retrained_array))
        ),
        "difference_pearson_r": float(
            np.corrcoef(published_array, retrained_array)[0, 1]
        )
        if retrained_array.size >= 2
        else None,
    }
    print("Reproduction:", json.dumps(reproduction, ensure_ascii=False))

    # Per-group swap comparison on the annotator-swapped subset.
    swapped_by_item: dict[str, dict[str, dict[str, float]]] = {}
    for item in swapped_items:
        swapped_by_item.setdefault(item.group_id, {})[item.side] = {
            str(seed): float(swapped_scores[seed][item.item_index])
            for seed in args.seeds
        }

    def tree_stats(trace: dict[str, Any]) -> dict[str, Any]:
        tree = trace.get("tree") or {}
        nodes = tree.get("graph_nodes_postorder") or []
        depths = [int(node["reasoning_depth"]) for node in nodes]
        return {
            "status": trace["status"],
            "thought_count": trace.get("thought_count"),
            "graph_node_count": len(nodes),
            "max_depth": max(depths) if depths else None,
            "directed_edge_count": tree.get("directed_edge_count"),
        }

    output: list[dict[str, Any]] = []
    reference_by_group = {
        record["dataset"]["group_id"]: record for record in reference_trees
    }
    for record in swapped_trees:
        group_id = record["dataset"]["group_id"]
        reference = reference_by_group[group_id]
        reference_scores_entry = matched_pairs.get(group_id)
        swapped_scores_entry = swapped_by_item.get(group_id)
        output.append(
            {
                "result_schema_version": RESULT_SCHEMA_VERSION,
                "experiment_id": EXPERIMENT_ID,
                "dataset": record["dataset"],
                "swap_run_signature": record["run_signature"],
                "fold": fold_map.get(record["dataset"]["problem_id"]),
                "reference": {
                    side: tree_stats(reference[side])
                    for side in ("positive", "negative")
                },
                "swapped": {
                    side: tree_stats(record[side])
                    for side in ("positive", "negative")
                },
                "reference_gatv2_scores": reference_scores_entry,
                "swapped_gatv2_scores": swapped_scores_entry,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "reproduction": reproduction,
        "n_splits": n_splits,
        "seeds": list(args.seeds),
        "reference_valid_pairs": len(items) // 2,
        "swapped_valid_pairs": len(swapped_items) // 2,
        "training_runs": training_metadata,
    }
    (OUTPUT_DIR / "training_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    with RESULT_PATH.open("w", encoding="utf-8") as handle:
        for record in output:
            handle.write(
                json.dumps(
                    record, ensure_ascii=False, separators=(",", ":")
                )
                + "\n"
            )
    print(f"Wrote {len(output):,} comparison groups to {RESULT_PATH}")


if __name__ == "__main__":
    main()
