#!/usr/bin/env python3
"""Generate the final paper figures from the frozen experiment snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch


REPO_ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = REPO_ROOT / "experiment_outputs"
HF_REVISION = "14d739a7d750314239801ebc938d6b5c0b441241"

CONFIGS = (
    ("openr1-math", "OpenR1"),
    ("acemath-mixed", "AceMath"),
    ("opencode-reasoning2", "OpenCode"),
    ("general-agentbench", "AgentBench"),
)

COLORS = {
    "navy": "#244F73",
    "blue": "#3A78A8",
    "teal": "#3F8C7A",
    "green": "#5B8F62",
    "orange": "#D3873F",
    "red": "#B7544D",
    "purple": "#765A92",
    "gold": "#C49A35",
    "gray": "#8D9298",
    "light_gray": "#D9D8D4",
    "ink": "#263238",
    "grid": "#D9DEE3",
    "paper": "#FFFFFF",
}

READER_COLORS = {
    "length4": COLORS["gray"],
    "format5": COLORS["orange"],
    "tda28": COLORS["blue"],
    "tda28_plus_format5": COLORS["purple"],
    "length-only": COLORS["gray"],
    "gatv2": COLORS["teal"],
}

MARGIN_METHODS = (
    ("sarl", "SARL"),
    ("tda28", "TDA"),
    ("gatv2", "LCoT2Tree"),
    ("format5", "Format5"),
)
# AAAI Press rejects figure text below 7pt as printed. The figures are drawn
# 3.35in wide and set at \columnwidth (3.31in), so 7.2pt prints at 7.1pt.
MIN_FONT_SIZE = 7.2

MARGIN_DISPLAY_LIMIT = 4.0
MARGIN_ASINH_SCALE = 0.25

# Row labels for the TDA heatmap; the H0/H1 prefix is carried by the
# brackets drawn beside the rows instead of repeated in every label.
HOMOLOGY_SHORT_LABELS = {
    "h0 count": "Count",
    "h0 entropy": "Entropy",
    "h0 total lifetime": "Total lifetime",
    "h1 count": "Count",
    "h1 entropy": "Entropy",
    "h1 total lifetime": "Total lifetime",
    "h1 betti peak": "Betti peak",
    "h1 landscape mean": "Landscape mean",
}

TREND_PERIODS = (
    "22H1", "22H2", "23H1", "23H2", "24H1", "24H2", "25H1", "25H2", "26H1",
)
TREND_TOTAL = 75
# Categorical accents shared with the pipeline figure; the four-color set
# (bar blue + three method accents) passes the CVD palette validator.
TREND_BAR = "#3A78A8"
TREND_BAR_DARK = "#1F3B63"
TREND_SLATE = "#5A6B7F"
TREND_SLATE_SOFT = "#8A96A5"
TREND_GREEN = "#12A06B"    # SARL
TREND_AMBER = "#C07E0E"    # The Shape of Reasoning (TDA)
TREND_MAGENTA = "#B2265A"  # LCoT2Tree


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figure",
        default="all",
        choices=("all", "margins", "sarl", "tda", "trend"),
        help="Figure family to generate.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=FIGURE_DIR)
    return parser.parse_args()


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["TeX Gyre Termes", "Tinos", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "legend.fontsize": 7.1,
            "axes.linewidth": 0.7,
            "axes.edgecolor": COLORS["ink"],
            "axes.labelcolor": COLORS["ink"],
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "text.color": COLORS["ink"],
            "figure.facecolor": COLORS["paper"],
            "axes.facecolor": COLORS["paper"],
            "savefig.facecolor": COLORS["paper"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        }
    )
    # matplotlib falls back silently when a named font is missing, which
    # would ship figures set in a font that does not match the paper body.
    resolved = font_manager.findfont(
        font_manager.FontProperties(family="serif"), fallback_to_default=False
    )
    if "termes" not in Path(resolved).name.lower():
        raise RuntimeError(
            f"TeX Gyre Termes is not installed (serif resolved to {resolved}); "
            "install it into ~/.fonts and clear ~/.cache/matplotlib"
        )


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_luminance(rgba: tuple[float, ...]) -> float:
    return 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]


def _shrink_to_fit(fig: plt.Figure, labels: list, budget_inches: float) -> None:
    """Step tick labels down until the widest clears its column."""
    renderer = fig.canvas.get_renderer()
    for _ in range(30):
        widest = max(
            label.get_window_extent(renderer).width / fig.dpi
            for label in labels
        )
        if widest <= budget_inches:
            return
        for label in labels:
            label.set_fontsize(label.get_fontsize() - 0.1)


def style_axis(ax: plt.Axes, axis: str = "x") -> None:
    ax.grid(axis=axis, color=COLORS["grid"], linewidth=0.55, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_figure(
    fig: plt.Figure,
    stem: str,
    output_dir: Path,
    include_svg: bool = False,
    crop: bool = True,
) -> tuple[list[Path], dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"{stem}.pdf"
    png_path = output_dir / f"{stem}.png"
    save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.04} if crop else {}
    fig.savefig(pdf_path, **save_kwargs)
    fig.savefig(png_path, dpi=300, **save_kwargs)
    outputs = [pdf_path, png_path]
    if include_svg:
        svg_path = output_dir / f"{stem}.svg"
        fig.savefig(svg_path, **save_kwargs)
        outputs.append(svg_path)
    plt.close(fig)
    metadata = {
        path.name: {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in outputs
    }
    return outputs, metadata


def _store_unique_score(
    scores: dict[str, float],
    group_id: str,
    score: float,
    source: Path,
) -> None:
    if group_id in scores:
        raise ValueError(f"Duplicate group_id in {source}: {group_id}")
    if not np.isfinite(score):
        raise ValueError(f"Non-finite score in {source}: {group_id}")
    scores[group_id] = float(score)


def load_margin_distribution_data() -> tuple[
    dict[str, dict[str, np.ndarray]], set[Path], dict[str, Any]
]:
    matched: dict[str, dict[str, np.ndarray]] = {}
    sources: set[Path] = set()
    statistics: dict[str, Any] = {
        "cohort": "intersection of method-valid group_ids within each configuration",
        "normalization": (
            "raw paired margin divided by the method-level sample standard "
            "deviation pooled over all matched configurations; no mean centering"
        ),
        "configurations": {},
        "method_scales": {},
        "display": {
            "x_limit_in_pooled_sd": MARGIN_DISPLAY_LIMIT,
            "signed_asinh_scale": MARGIN_ASINH_SCALE,
            "collision_bar_height": "0.38 times the collision rate",
            "outside_display_count": {},
        },
    }

    for config, label in CONFIGS:
        sarl_path = (
            EXPERIMENT_ROOT
            / "exp_sarl_trace_pairs"
            / f"results_{config}.jsonl"
        )
        tda_path = (
            EXPERIMENT_ROOT
            / "exp_tda_trace_pairs"
            / f"results_{config}.jsonl"
        )
        lcot_path = (
            EXPERIMENT_ROOT
            / "exp_lcot2tree_trace_pairs"
            / f"results_{config}.jsonl"
        )
        baseline_path = (
            EXPERIMENT_ROOT
            / "exp_simple_baselines_trace_pairs"
            / f"results_{config}.jsonl"
        )
        sources.update((sarl_path, tda_path, lcot_path, baseline_path))

        method_scores: dict[str, dict[str, float]] = {
            key: {} for key, _ in MARGIN_METHODS
        }

        for row in iter_jsonl(sarl_path):
            positive = row["positive"]
            negative = row["negative"]
            if (
                positive["status"] == "ok"
                and negative["status"] == "ok"
                and positive["num_steps"] >= 2
                and negative["num_steps"] >= 2
            ):
                _store_unique_score(
                    method_scores["sarl"],
                    row["dataset"]["group_id"],
                    row["pair"]["score_difference"],
                    sarl_path,
                )

        for row in iter_jsonl(tda_path):
            readers = row.get("readers") or {}
            if row["cv"]["eligible"] and "tda28" in readers:
                _store_unique_score(
                    method_scores["tda28"],
                    row["dataset"]["group_id"],
                    readers["tda28"]["difference"],
                    tda_path,
                )

        for row in iter_jsonl(lcot_path):
            readers = row.get("readers") or {}
            gatv2 = readers.get("gatv2") or {}
            seed_scores = gatv2.get("seed_scores") or {}
            differences = [
                score["difference"]
                for _, score in sorted(seed_scores.items())
                if isinstance(score, dict)
                and np.isfinite(score.get("difference", np.nan))
            ]
            if row["cv"]["eligible"] and len(differences) == 5:
                _store_unique_score(
                    method_scores["gatv2"],
                    row["dataset"]["group_id"],
                    float(np.mean(differences)),
                    lcot_path,
                )

        for row in iter_jsonl(baseline_path):
            if row.get("record_type") != "pair_prediction":
                continue
            difference = (
                row["positive"]["oof_scores"]["format5"]
                - row["negative"]["oof_scores"]["format5"]
            )
            _store_unique_score(
                method_scores["format5"],
                row["group_id"],
                difference,
                baseline_path,
            )

        common_group_ids = sorted(
            set.intersection(*(set(scores) for scores in method_scores.values()))
        )
        if not common_group_ids:
            raise ValueError(f"No common valid group_ids for {config}")

        matched[config] = {}
        method_statistics: dict[str, Any] = {}
        for method, _ in MARGIN_METHODS:
            values = np.asarray(
                [method_scores[method][group_id] for group_id in common_group_ids],
                dtype=float,
            )
            matched[config][method] = values
            method_statistics[method] = {
                "strict_pairwise_accuracy": float(np.mean(values > 0.0)),
                "collision_rate": float(np.mean(values == 0.0)),
                "positive_wins": int(np.sum(values > 0.0)),
                "negative_wins": int(np.sum(values < 0.0)),
                "collisions": int(np.sum(values == 0.0)),
                "raw_margin_min": float(np.min(values)),
                "raw_margin_max": float(np.max(values)),
            }
        statistics["configurations"][config] = {
            "label": label,
            "common_pair_count": len(common_group_ids),
            "eligible_pair_counts": {
                method: len(scores) for method, scores in method_scores.items()
            },
            "methods": method_statistics,
        }

    for method, _ in MARGIN_METHODS:
        pooled = np.concatenate([matched[config][method] for config, _ in CONFIGS])
        scale = float(np.std(pooled, ddof=1))
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"Invalid pooled margin scale for {method}: {scale}")
        statistics["method_scales"][method] = scale
        statistics["display"]["outside_display_count"][method] = int(
            np.sum(np.abs(pooled / scale) > MARGIN_DISPLAY_LIMIT)
        )

    return matched, sources, statistics


def _smooth_histogram(counts: np.ndarray, sigma: float = 1.35) -> np.ndarray:
    radius = max(2, int(np.ceil(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= np.sum(kernel)
    return np.convolve(counts.astype(float), kernel, mode="same")


def make_margin_distribution_figure(
    output_dir: Path,
) -> tuple[list[Path], dict[str, Any], set[Path], dict[str, Any]]:
    matched, sources, statistics = load_margin_distribution_data()
    figure, axes = plt.subplots(2, 2, figsize=(3.35, 3.35), sharex=True)
    axes_flat = axes.ravel()

    raw_x_limit = MARGIN_DISPLAY_LIMIT
    x_limit = float(np.arcsinh(raw_x_limit / MARGIN_ASINH_SCALE))
    bins = np.linspace(-x_limit, x_limit, 57)
    centers = (bins[:-1] + bins[1:]) / 2.0
    bin_width = bins[1] - bins[0]
    row_positions = np.arange(len(CONFIGS) - 1, -1, -1, dtype=float)

    for panel_index, ((method, title), axis) in enumerate(
        zip(MARGIN_METHODS, axes_flat, strict=True)
    ):
        scale = statistics["method_scales"][method]
        for row_y, (config, dataset_label) in zip(
            row_positions, CONFIGS, strict=True
        ):
            raw_values = matched[config][method]
            standardized_values = raw_values / scale
            values = np.arcsinh(standardized_values / MARGIN_ASINH_SCALE)
            nonzero = values[values != 0.0]
            counts, _ = np.histogram(nonzero, bins=bins)
            smoothed = _smooth_histogram(counts)

            histogram_peak = max(float(np.max(counts)), 1.0)
            smooth_peak = max(float(np.max(smoothed)), 1.0)
            histogram_height = counts / histogram_peak * 0.25
            smooth_height = smoothed / smooth_peak * 0.40
            negative_mask = centers < 0.0
            positive_mask = centers > 0.0

            axis.bar(
                centers[negative_mask],
                histogram_height[negative_mask],
                width=bin_width * 0.92,
                bottom=row_y,
                color=COLORS["red"],
                alpha=0.32,
                linewidth=0,
                zorder=1,
            )
            axis.bar(
                centers[positive_mask],
                histogram_height[positive_mask],
                width=bin_width * 0.92,
                bottom=row_y,
                color=COLORS["blue"],
                alpha=0.32,
                linewidth=0,
                zorder=1,
            )
            zero_height = float(np.interp(0.0, centers, smooth_height))
            negative_x = np.concatenate((centers[negative_mask], [0.0]))
            negative_height = np.concatenate(
                (smooth_height[negative_mask], [zero_height])
            )
            positive_x = np.concatenate(([0.0], centers[positive_mask]))
            positive_height = np.concatenate(
                ([zero_height], smooth_height[positive_mask])
            )
            axis.fill_between(
                negative_x,
                row_y,
                row_y + negative_height,
                color=COLORS["red"],
                alpha=0.22,
                linewidth=0,
                zorder=2,
            )
            axis.fill_between(
                positive_x,
                row_y,
                row_y + positive_height,
                color=COLORS["blue"],
                alpha=0.22,
                linewidth=0,
                zorder=2,
            )
            axis.plot(
                negative_x,
                row_y + negative_height,
                color=COLORS["red"],
                linewidth=0.62,
                zorder=3,
            )
            axis.plot(
                positive_x,
                row_y + positive_height,
                color=COLORS["blue"],
                linewidth=0.62,
                zorder=3,
            )

            config_statistics = statistics["configurations"][config]
            method_statistics = config_statistics["methods"][method]
            collision_rate = method_statistics["collision_rate"]
            if collision_rate > 0.0:
                axis.bar(
                    0.0,
                    collision_rate * 0.38,
                    width=bin_width * 0.72,
                    bottom=row_y,
                    color=COLORS["gold"],
                    alpha=0.78,
                    linewidth=0,
                    zorder=4,
                )
            axis.axhline(
                row_y,
                color=COLORS["grid"],
                linewidth=0.55,
                zorder=0,
            )
            annotation = (
                f"n={config_statistics['common_pair_count']:,}  "
                f"win={method_statistics['strict_pairwise_accuracy']:.2f}  "
                f"coll={collision_rate:.2f}"
            )
            axis.text(
                x_limit * 0.98,
                row_y + 0.46,
                annotation,
                ha="right",
                va="bottom",
                fontsize=MIN_FONT_SIZE,
                color=COLORS["ink"],
                bbox={
                    "facecolor": COLORS["paper"],
                    "edgecolor": "none",
                    "alpha": 1.0,
                    "pad": 0.5,
                },
                zorder=5,
            )

        axis.axvline(
            0.0,
            color=COLORS["gray"],
            linestyle=(0, (3, 2)),
            linewidth=0.38,
            alpha=0.72,
            zorder=0,
        )
        axis.text(
            -0.035,
            1.02,
            chr(ord("A") + panel_index),
            transform=axis.transAxes,
            fontsize=8.2,
            fontweight="bold",
            ha="right",
            va="bottom",
        )
        axis.text(
            0.0,
            1.02,
            title,
            transform=axis.transAxes,
            fontsize=7.4,
            fontweight="bold",
            ha="left",
            va="bottom",
        )
        axis.set_yticks(row_positions + 0.12)
        if panel_index % 2 == 0:
            axis.set_yticklabels(
                [label for _, label in CONFIGS], fontsize=MIN_FONT_SIZE
            )
            for tick_label in axis.get_yticklabels():
                tick_label.set_rotation(27)
                tick_label.set_rotation_mode("anchor")
                tick_label.set_horizontalalignment("right")
                tick_label.set_verticalalignment("center")
        else:
            axis.set_yticklabels([])
        axis.set_xlim(-x_limit, x_limit)
        # Headroom for the top row's annotation below the panel title.
        axis.set_ylim(-0.12, row_positions[0] + 0.82)
        raw_ticks = np.asarray([-4.0, -1.0, 0.0, 1.0, 4.0])
        axis.set_xticks(np.arcsinh(raw_ticks / MARGIN_ASINH_SCALE))
        axis.set_xticklabels(
            ["-4", "-1", "0", "1", "4"], fontsize=MIN_FONT_SIZE
        )
        axis.grid(axis="x", color=COLORS["grid"], linewidth=0.5, alpha=0.75)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_visible(False)
        axis.tick_params(axis="y", length=0, pad=2)

    figure.subplots_adjust(
        left=0.185,
        right=0.995,
        top=0.94,
        bottom=0.055,
        wspace=0.09,
        hspace=0.19,
    )

    outputs, output_metadata = save_figure(
        figure,
        "paired_margin_distributions",
        output_dir,
        crop=False,
    )
    return outputs, output_metadata, sources, statistics


def load_sarl_data() -> tuple[dict[str, Any], set[Path]]:
    rows: list[dict[str, Any]] = []
    sources: set[Path] = set()
    for config, label in CONFIGS:
        path = (
            EXPERIMENT_ROOT
            / "exp_sarl_trace_pairs"
            / f"summary_{config}.json"
        )
        summary = read_json(path)
        sources.add(path)
        cohort = summary["overall"]["valid_pairs"]
        metric = cohort["score_metrics"]["score"]
        rows.append(
            {
                "config": config,
                "label": label,
                "n": cohort["pair_count"],
                "accuracy": metric["ordering"]["strict_pairwise_accuracy"],
                "accuracy_ci": metric["bootstrap"]["strict_pairwise_accuracy"][
                    "ci95"
                ],
                "positive_wins": metric["ordering"]["positive_wins"],
                "negative_wins": metric["ordering"]["negative_wins"],
                "ties": metric["ordering"]["ties"],
                "tie_rate": metric["ordering"]["tie_rate"],
                "mean_difference": metric["difference"]["sample_mean"],
                "mean_difference_ci": metric["bootstrap"]["mean_difference"][
                    "ci95"
                ],
            }
        )

    prm_summary_path = EXPERIMENT_ROOT / "exp_sarl_prm800k" / "summary.json"
    prm_results_path = EXPERIMENT_ROOT / "exp_sarl_prm800k" / "results.jsonl"
    prm_summary = read_json(prm_summary_path)
    sources.update({prm_summary_path, prm_results_path})
    prm_metric = prm_summary["candidate_pairs"]["score_metrics"]["score"]
    prm = {
        "label": "PRM local",
        "n": prm_summary["candidate_pairs"]["pair_count"],
        "accuracy": prm_metric["ordering"]["strict_pairwise_accuracy"],
        "accuracy_ci": prm_metric["bootstrap"]["strict_pairwise_accuracy"]["ci95"],
        "positive_wins": prm_metric["ordering"]["positive_wins"],
        "negative_wins": prm_metric["ordering"]["negative_wins"],
        "ties": prm_metric["ordering"]["ties"],
        "tie_rate": prm_metric["ordering"]["tie_rate"],
        "mean_difference": prm_metric["difference"]["sample_mean"],
        "mean_difference_ci": prm_metric["bootstrap"]["mean_difference"]["ci95"],
    }

    both_k2 = 0
    tied_k2 = 0
    non_k2 = 0
    tied_non_k2 = 0
    for row in iter_jsonl(prm_results_path):
        pair = row["candidate_pair"]
        positive = pair["positive"]["graph_result"]
        negative = pair["negative"]["graph_result"]
        is_tie = abs(pair["score_difference"]) <= 1e-12
        if (
            positive["configured_cluster_count"] == 2
            and negative["configured_cluster_count"] == 2
        ):
            both_k2 += 1
            tied_k2 += int(is_tie)
        else:
            non_k2 += 1
            tied_non_k2 += int(is_tie)

    prefix_points = []
    for point in prm_summary["prefix_curves"]["by_prefix_step_count"]:
        n = point["prefix_step_count"]
        count = point["question_count"]
        if 3 <= n <= 20 and count >= 20:
            metric = point["score_metrics"]["score"]
            prefix_points.append(
                {
                    "n": n,
                    "count": count,
                    "rate": metric["change_rate"],
                    "ci": metric["bootstrap"]["change_rate"]["ci95"],
                }
            )

    data = {
        "rows": rows,
        "prm": prm,
        "prm_mechanism": {
            "both_k2": both_k2,
            "tied_k2": tied_k2,
            "non_k2": non_k2,
            "tied_non_k2": tied_non_k2,
            "constant_curves": prm_summary["prefix_curves"][
                "constant_score_curves"
            ],
            "curve_count": prm_summary["prefix_curves"]["curve_count"],
            "point_count": prm_summary["prefix_curves"]["point_count"],
        },
        "prefix_points": prefix_points,
    }
    return data, sources


def make_sarl_figure(
    output_dir: Path,
) -> tuple[list[Path], dict[str, Any], set[Path], dict[str, Any]]:
    data, sources = load_sarl_data()
    points = data["prefix_points"]
    x = np.array([point["n"] for point in points])
    rate = np.array([point["rate"] for point in points]) * 100
    low = np.array([point["ci"][0] for point in points]) * 100
    high = np.array([point["ci"][1] for point in points]) * 100

    fig, axis = plt.subplots(figsize=(3.35, 2.02))
    axis.fill_between(x, low, high, color=COLORS["blue"], alpha=0.15, linewidth=0)
    axis.plot(
        x,
        rate,
        color=COLORS["blue"],
        marker="o",
        markersize=3.0,
        linewidth=1.15,
    )
    for threshold, label in ((9, "$k$: 2 to 3"), (16, "$k$: 3 to 4")):
        axis.axvline(
            threshold,
            color=COLORS["orange"],
            linestyle="--",
            linewidth=0.9,
        )
        index = np.flatnonzero(x == threshold)
        if index.size:
            value = rate[index[0]]
            axis.scatter(
                [threshold],
                [value],
                s=28,
                color=COLORS["orange"],
                edgecolor="white",
                linewidth=0.6,
                zorder=5,
            )
            axis.annotate(
                f"{value:.0f}%",
                xy=(threshold, value),
                xytext=(threshold + (0.55 if threshold == 9 else -2.2), 82),
                arrowprops={
                    "arrowstyle": "-",
                    "color": COLORS["orange"],
                    "lw": 0.7,
                },
                fontsize=6.8,
                color=COLORS["orange"],
            )
        axis.text(
            threshold + 0.2,
            103,
            label,
            color=COLORS["orange"],
            fontsize=6.5,
            ha="left",
            va="top",
        )
    axis.set_xlim(x.min() - 0.5, x.max() + 0.5)
    axis.set_ylim(0, 106)
    axis.set_xlabel("Prefix length after adding a step")
    axis.set_ylabel("Reward-change rate (%)")
    style_axis(axis, "y")
    fig.subplots_adjust(left=0.18, right=0.98, top=0.97, bottom=0.20)

    outputs, output_metadata = save_figure(
        fig, "sarl_prm800k_sensitivity", output_dir
    )
    stats = {
        "trace_pair_results": data["rows"],
        "prm_pair_result": data["prm"],
        "prm_mechanism": data["prm_mechanism"],
        "prefix_points": data["prefix_points"],
    }
    return outputs, output_metadata, sources, stats


def load_tda_data() -> tuple[dict[str, Any], set[Path]]:
    summaries: dict[str, dict[str, Any]] = {}
    sources: set[Path] = set()
    for config, _ in CONFIGS:
        path = EXPERIMENT_ROOT / "exp_tda_trace_pairs" / f"summary_{config}.json"
        summaries[config] = read_json(path)
        sources.add(path)

    correlations: dict[str, dict[str, float]] = {}
    for config, _ in CONFIGS:
        correlations[config] = {
            feature: values["spearman"]
            for feature, values in summaries[config]["overall"][
                "tda_step_correlations"
            ].items()
        }
    features = sorted(
        next(iter(correlations.values())),
        key=lambda feature: np.mean(
            [abs(correlations[config][feature]) for config, _ in CONFIGS]
        ),
        reverse=True,
    )[:8]
    return {"summaries": summaries, "features": features}, sources


def make_tda_figure(
    output_dir: Path,
) -> tuple[list[Path], dict[str, Any], set[Path], dict[str, Any]]:
    data, sources = load_tda_data()
    summaries = data["summaries"]
    features = data["features"]
    matrix = np.array(
        [
            [
                summaries[config]["overall"]["tda_step_correlations"][feature][
                    "spearman"
                ]
                for config, _ in CONFIGS
            ]
            for feature in features
        ]
    )
    sequential_blue = mpl.colors.LinearSegmentedColormap.from_list(
        "audit_blues", ["#EDF4FA", "#4B7EA6", "#0F2C47"]
    )
    lightness = [
        _relative_luminance(sequential_blue(t)) for t in np.linspace(0, 1, 24)
    ]
    if (np.diff(lightness) > 0.004).any():
        raise AssertionError("heatmap ramp must darken monotonically")
    norm = mpl.colors.Normalize(0.70, 1.0)

    fig, axis = plt.subplots(figsize=(3.35, 2.2))
    left, right, top, bottom = 0.30, 0.845, 0.965, 0.115
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    axis.pcolormesh(
        np.arange(len(CONFIGS) + 1),
        np.arange(len(features) + 1),
        matrix,
        cmap=sequential_blue,
        norm=norm,
        edgecolors=COLORS["paper"],
        linewidth=1.9,
    )
    axis.set_xlim(0, len(CONFIGS))
    axis.set_ylim(0, len(features))
    axis.invert_yaxis()
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            cell = sequential_blue(norm(value))
            axis.text(
                column_index + 0.5,
                row_index + 0.5,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=6.5,
                fontweight="bold",
                color="white" if _relative_luminance(cell) < 0.56
                else COLORS["ink"],
            )
    # The homology prefix moves out of every row label and into the brackets.
    feature_labels = [
        HOMOLOGY_SHORT_LABELS[
            feature.replace("_", " ").replace("total life", "total lifetime")
        ]
        for feature in features
    ]
    axis.set_yticks(np.arange(len(features)) + 0.5, feature_labels)
    axis.set_xticks(
        np.arange(len(CONFIGS)) + 0.5,
        [label for _, label in CONFIGS],
        fontweight="bold",
    )
    axis.tick_params(axis="x", labelsize=6.2, length=0, pad=2.0)
    axis.tick_params(axis="y", labelsize=6.3, length=0, pad=2.0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    _shrink_to_fit(fig, axis.get_xticklabels(),
                   0.92 * (right - left) / len(CONFIGS) * fig.get_figwidth())
    axis.plot([0, len(CONFIGS)], [3, 3], color="#B9BFC4", lw=0.6, zorder=6)

    plot_height = top - bottom
    for first, last, label, tone in (
        (0, 3, "$H_0$", sequential_blue(0.45)),
        (3, len(features), "$H_1$", sequential_blue(0.95)),
    ):
        y_high = top - plot_height * (first / len(features)) - 0.004
        y_low = top - plot_height * (last / len(features)) + 0.004
        fig.add_artist(
            mpl.lines.Line2D(
                [0.022, 0.022], [y_low, y_high], color=tone, lw=2.4,
                solid_capstyle="round",
            )
        )
        fig.text(
            0.048,
            (y_low + y_high) / 2,
            label,
            fontsize=7.4,
            fontweight="bold",
            color=tone,
            ha="left",
            va="center",
        )

    colorbar = fig.colorbar(
        mpl.cm.ScalarMappable(cmap=sequential_blue, norm=norm),
        ax=axis,
        fraction=0.045,
        pad=0.03,
    )
    colorbar.set_label("Spearman's $\\rho$", fontsize=6.4, rotation=90,
                       labelpad=4)
    colorbar.set_ticks([0.70, 0.80, 0.90, 1.00])
    colorbar.ax.tick_params(labelsize=6.0, length=2, color=COLORS["grid"])
    colorbar.outline.set_visible(False)

    outputs, output_metadata = save_figure(
        fig, "tda_cardinality_coupling", output_dir
    )
    stats = {
        "heatmap_features": features,
        "heatmap_spearman": matrix.tolist(),
    }
    return outputs, output_metadata, sources, stats


def load_trend_counts() -> tuple[list[int], Path]:
    import csv as csv_module
    from collections import Counter

    csv_path = REPO_ROOT / "trace_structure_trend" / "trace_structure_trend_data.csv"
    counter: Counter[str] = Counter()
    with csv_path.open(encoding="utf-8") as handle:
        for row in csv_module.DictReader(handle):
            year, month, _ = row["first_submission_date"].split("-")
            counter[f"{year[2:]}{'H1' if int(month) <= 6 else 'H2'}"] += 1
    values = [counter.get(period, 0) for period in TREND_PERIODS]
    if sum(values) != TREND_TOTAL:
        raise ValueError(f"Trend corpus changed: {sum(values)} != {TREND_TOTAL}")
    return values, csv_path


def _trend_rounded_bar(ax: plt.Axes, x: float, height: float, width: float,
                       aspect: float) -> None:
    """Bar with a rounded top; the bottom rounding is hidden below y=0."""
    radius = min(0.16, width / 2, height / 2)
    ax.add_patch(FancyBboxPatch(
        (x - width / 2, -radius * aspect),
        width, height + radius * aspect,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        mutation_aspect=aspect,
        linewidth=0, facecolor=TREND_BAR, clip_on=True,
    ))


def make_trend_figure(
    output_dir: Path,
) -> tuple[list[Path], dict[str, Any], set[Path], dict[str, Any]]:
    values, csv_path = load_trend_counts()
    fig_w, fig_h = 3.35, 2.00
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.subplots_adjust(left=0.015, right=0.995, top=0.99, bottom=0.115)

    ax.set_xlim(-0.75, 8.75)
    ax.set_ylim(0, 41)
    plot_w = fig_w * (0.995 - 0.015)
    plot_h = fig_h * (0.99 - 0.115)
    aspect = (41 / plot_h) / (9.5 / plot_w)

    for x, value in enumerate(values):
        if value > 0:
            _trend_rounded_bar(ax, x, value, 0.62, aspect)
    for x, value in enumerate(values):
        if value >= 10:
            ax.text(x, value + 1.1, str(value), ha="center", va="bottom",
                    fontsize=8, fontweight="bold", color=TREND_BAR_DARK)
        elif value > 0:
            ax.text(x, value + 0.9, str(value), ha="center", va="bottom",
                    fontsize=MIN_FONT_SIZE, color=TREND_SLATE)

    # Headline badge
    ax.text(-0.55, 40.4, f"{TREND_TOTAL} studies", ha="left", va="top",
            fontsize=10, fontweight="bold", color=TREND_BAR_DARK)
    ax.text(1.5, 40.0, "through Jun 2026", ha="left", va="top",
            fontsize=MIN_FONT_SIZE, color=TREND_SLATE)
    ax.text(-0.55, 36.8, "new post-hoc trace-structure papers per half-year",
            ha="left", va="top", fontsize=MIN_FONT_SIZE,
            color=TREND_SLATE_SOFT, style="italic")

    # Legend on one line: a boxed two-row key left too much empty space here.
    legend_y = 32.6
    ax.plot([-0.45], [legend_y], marker="D", markersize=3.0, zorder=5,
            markerfacecolor="white", markeredgecolor=TREND_SLATE,
            markeredgewidth=0.8)
    milestone_key = ax.text(
        -0.28, legend_y, "context milestones (not counted)", ha="left",
        va="center", fontsize=MIN_FONT_SIZE, color=TREND_SLATE, zorder=5)
    # The second key starts where the first one ends, so the line keeps
    # clear of the 26H1 bar whatever the type size.
    fig.canvas.draw()
    key_end = ax.transData.inverted().transform(
        milestone_key.get_window_extent().get_points()
    )[1][0]
    for offset, color in ((0.32, TREND_MAGENTA), (0.48, TREND_AMBER),
                          (0.64, TREND_GREEN)):
        ax.plot([key_end + offset], [legend_y], marker="o", markersize=3.4,
                zorder=5, markerfacecolor=color, markeredgecolor="white",
                markeredgewidth=0.7)
    ax.text(key_end + 0.82, legend_y, "audited in this paper", ha="left",
            va="center", fontsize=MIN_FONT_SIZE, color=TREND_SLATE, zorder=5)

    # Context milestones: staircase event stems with baseline pins
    milestones = [
        ("CoT", 0.0, 0.4, 25.4, "center", 0.0),
        ("GRPO", 4.0, 4.4, 19.2, "center", 4.0),
        ("DPSK-R1", 5.5, 0.4, 14.4, "right", 5.62),
    ]
    for label, x_stem, y_from, y_to, ha, x_label in milestones:
        ax.plot([x_stem, x_stem], [y_from, y_to], color=TREND_SLATE_SOFT,
                linewidth=0.8, linestyle=(0, (2.5, 2.2)), zorder=1)
        ax.plot([x_stem], [0.0], marker="D", markersize=3.4, zorder=6,
                markerfacecolor="white", markeredgecolor=TREND_SLATE,
                markeredgewidth=0.9, clip_on=False)
        ax.text(x_label, y_to + 1.0, label, ha=ha, va="bottom",
                fontsize=7.2, color=TREND_SLATE, fontweight="bold")

    # Sparse-era note over the 2022H1--2024H2 stubs
    ax.text(2.0, 7.4, "5 papers in 3 years", ha="center", va="bottom",
            fontsize=MIN_FONT_SIZE, color=TREND_SLATE, style="italic")

    # Audited methods, flagged with the pipeline-figure accents
    flags = [
        ("LCoT2Tree", TREND_MAGENTA, 6, values[6], 4.55, 27.4, -0.22),
        ("TDA", TREND_AMBER, 7, values[7], 6.05, 28.6, -0.25),
        ("SARL", TREND_GREEN, 8, values[8], 7.05, 39.4, -0.18),
    ]
    for label, color, x_bar, y_bar, x_text, y_text, rad in flags:
        ax.plot([x_bar], [y_bar], marker="o", markersize=4.6, zorder=6,
                markerfacecolor=color, markeredgecolor="white",
                markeredgewidth=0.9)
        ax.annotate(
            label,
            xy=(x_bar - 0.06, y_bar + 0.4), xytext=(x_text, y_text),
            ha="right", va="center", fontsize=7.4, color=color,
            fontweight="bold",
            arrowprops={
                "arrowstyle": "-",
                "color": color,
                "linewidth": 0.7,
                "alpha": 0.75,
                "connectionstyle": f"arc3,rad={rad}",
                "shrinkA": 2.0,
                "shrinkB": 3.2,
            },
        )

    # Axes: baseline only, direct labels carry the values
    ax.set_xticks(range(len(TREND_PERIODS)))
    ax.set_xticklabels(TREND_PERIODS, fontsize=MIN_FONT_SIZE,
                       color=TREND_SLATE)
    ax.tick_params(axis="x", length=0, pad=5.5)
    ax.set_yticks([])
    for spine in ("left", "right", "top"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(TREND_SLATE_SOFT)
    ax.spines["bottom"].set_linewidth(0.8)

    outputs, metadata = save_figure(
        fig, "trace_structure_research_trend", output_dir
    )
    stats = {
        "total": int(sum(values)),
        "per_period_counts": values,
        "periods": list(TREND_PERIODS),
    }
    return outputs, metadata, {csv_path}, stats


def validate_statistics(statistics: dict[str, Any]) -> None:
    if "margins" in statistics:
        margins = statistics["margins"]
        observed_counts = [
            margins["configurations"][config]["common_pair_count"]
            for config, _ in CONFIGS
        ]
        assert observed_counts == [1816, 1481, 1872, 299]
        for config, _ in CONFIGS:
            methods = margins["configurations"][config]["methods"]
            assert methods["tda28"]["collisions"] == 0
            assert methods["format5"]["collisions"] == 0
            for method, _ in MARGIN_METHODS:
                method_stats = methods[method]
                assert (
                    method_stats["positive_wins"]
                    + method_stats["negative_wins"]
                    + method_stats["collisions"]
                    == margins["configurations"][config]["common_pair_count"]
                )
    if "sarl" in statistics:
        sarl = statistics["sarl"]
        assert [row["n"] for row in sarl["trace_pair_results"]] == [
            1984,
            1678,
            1998,
            436,
        ]
        assert sarl["prm_pair_result"]["n"] == 2000
        assert sarl["prm_pair_result"]["ties"] == 1915
        assert sarl["prm_mechanism"]["both_k2"] == 1513
        assert sarl["prm_mechanism"]["tied_k2"] == 1513
        assert sarl["prm_mechanism"]["point_count"] == 9235
    if "tda" in statistics:
        assert len(statistics["tda"]["heatmap_features"]) == 8
        assert np.asarray(statistics["tda"]["heatmap_spearman"]).shape == (8, 4)
    if "trend" in statistics:
        trend = statistics["trend"]
        assert trend["total"] == TREND_TOTAL
        assert trend["per_period_counts"] == [0, 0, 1, 1, 1, 2, 15, 18, 37]


def validate_outputs(outputs: list[Path]) -> None:
    for path in outputs:
        assert path.exists(), path
        assert path.stat().st_size > 2_000, path
        if path.suffix == ".pdf":
            assert path.read_bytes().startswith(b"%PDF"), path
        if path.suffix == ".png":
            assert path.read_bytes().startswith(b"\x89PNG"), path


def main() -> None:
    args = parse_args()
    apply_style()
    builders = {
        "margins": make_margin_distribution_figure,
        "sarl": make_sarl_figure,
        "tda": make_tda_figure,
        "trend": make_trend_figure,
    }
    selected = list(builders) if args.figure == "all" else [args.figure]

    all_outputs: list[Path] = []
    all_sources: set[Path] = set()
    output_metadata: dict[str, Any] = {}
    statistics: dict[str, Any] = {}
    for name in selected:
        outputs, metadata, sources, stats = builders[name](args.output_dir)
        all_outputs.extend(outputs)
        all_sources.update(sources)
        output_metadata.update(metadata)
        statistics[name] = stats
        print(f"Generated {name}: {', '.join(path.name for path in outputs)}")

    if args.check:
        validate_statistics(statistics)
        validate_outputs(all_outputs)
        print("All statistical and file checks passed.")

    input_metadata = {
        str(path.relative_to(REPO_ROOT)): {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(all_sources)
    }
    manifest_path = args.output_dir / "statistical_figures_manifest.json"
    manifest_figures = selected
    if args.figure != "all" and manifest_path.exists():
        # Partial regeneration keeps the other figures' provenance intact.
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_figures = sorted(set(previous.get("figures", [])) | set(selected))
        input_metadata = {**previous.get("inputs", {}), **input_metadata}
        output_metadata = {**previous.get("outputs", {}), **output_metadata}
        statistics = {**previous.get("statistics", {}), **statistics}
    manifest = {
        "generator": Path(__file__).name,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hf_dataset": "Ki-Seki/trace-structure-exp",
        "hf_revision": HF_REVISION,
        "seed": args.seed,
        "figures": manifest_figures,
        "inputs": input_metadata,
        "outputs": output_metadata,
        "statistics": statistics,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
