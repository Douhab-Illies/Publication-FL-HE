"""Figures 2-4, sized for one column of a two-column paper. A model keeps its color and line style everywhere."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

# Colorblind-safe in this order; the line styles keep the curves apart in black-and-white print.
STYLES = {
    "Fed. LR": ("#257de0", "-"),
    "Lin. SVM": ("#f47230", "--"),
    "Fed. RF": ("#00b894", "-."),
    "Fed. MLP": ("#f2a600", "-"),
    "GNB": ("#ee7fac", ":"),
}
INK, SECONDARY_INK, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": SECONDARY_INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.color": SECONDARY_INK,
        "ytick.color": SECONDARY_INK,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "legend.labelcolor": INK,
        "pdf.fonttype": 42,  # embed TrueType fonts: IEEE PDF eXpress rejects Type 3
    }
)


def roc_curves(y: np.ndarray, scores: dict[str, np.ndarray], path: Path) -> None:
    figure, axes = plt.subplots(figsize=(3.5, 3.0), layout="constrained")
    axes.plot([0, 1], [0, 1], color=AXIS, linewidth=1)
    axes.annotate("random", (0.5, 0.5), (4, -9), textcoords="offset points", color=SECONDARY_INK, fontsize=7)
    for model, values in scores.items():
        false_positive, true_positive, _ = roc_curve(y, values)
        _curve(axes, false_positive, true_positive, model, f"AUC {roc_auc_score(y, values):.3f}")
    axes.legend(loc="lower right", fontsize=7)
    _finish(figure, axes, "False positive rate", "True positive rate", path)


def precision_recall_curves(y: np.ndarray, scores: dict[str, np.ndarray], path: Path) -> None:
    figure, axes = plt.subplots(figsize=(3.5, 3.0), layout="constrained")
    for model, values in scores.items():
        precision, recall, _ = precision_recall_curve(y, values)
        _curve(axes, recall, precision, model, f"AP {average_precision_score(y, values):.3f}", drawstyle="steps-post")
    axes.legend(loc="lower left", fontsize=7)
    _finish(figure, axes, "Recall", "Precision", path)


def metric_bars(results: pd.DataFrame, path: Path) -> None:
    """``results``: metrics in rows, models in columns. Bars are grouped by metric, so models are compared directly."""
    figure, axes = plt.subplots(figsize=(7.16, 2.4), layout="constrained")
    width = 0.8 / len(results.columns)
    for rank, (model, values) in enumerate(results.items()):
        positions = np.arange(len(values)) + (rank - (len(results.columns) - 1) / 2) * width
        bars = axes.bar(positions, values, width, label=model, color=STYLES[model][0], edgecolor="white", linewidth=1)
        labels = [f"{value:.2f}".lstrip("0") for value in values]
        axes.bar_label(bars, labels, fontsize=5.5, color=SECONDARY_INK, padding=1)
    axes.set_xticks(range(len(results)), results.index, color=INK)
    axes.tick_params(axis="x", length=0)
    axes.set_yticks(np.linspace(0, 1, 6))
    axes.grid(axis="y")
    axes.set_ylabel("Score")
    figure.legend(loc="outside upper center", ncols=len(results.columns), fontsize=7)
    _save(figure, path)


def _curve(axes: plt.Axes, x: np.ndarray, y: np.ndarray, model: str, summary: str, **options) -> None:
    color, style = STYLES[model]
    axes.plot(x, y, color=color, linestyle=style, linewidth=1.6, label=f"{model} ({summary})", **options)


def _finish(figure: plt.Figure, axes: plt.Axes, x_label: str, y_label: str, path: Path) -> None:
    axes.set(xlabel=x_label, ylabel=y_label, xlim=(-0.01, 1.01), ylim=(-0.01, 1.02))
    axes.grid()
    _save(figure, path)


def _save(figure: plt.Figure, path: Path) -> None:
    for extension in ("pdf", "png"):
        figure.savefig(path.with_suffix(f".{extension}"), dpi=200)
    plt.close(figure)


def window_curve(window_df, path: Path, fr: bool = False) -> None:
    """C5 figure: spoofing ROC-AUC vs temporal-window length, one line per federated model (0 = base features)."""
    mean = window_df.groupby(["window", "model"])["AUC Spoofing"].mean().unstack("model")
    figure, axes = plt.subplots(figsize=(3.5, 2.6), layout="constrained")
    for model in ("Fed. LR", "Fed. RF", "Fed. MLP"):
        color, style = STYLES[model]
        axes.plot(mean.index, mean[model], color=color, linestyle=style, marker="o", markersize=3.5, linewidth=1.6, label=model.replace("Fed. ", ""))
    axes.set_xlabel("Fenêtre temporelle (flux ; 0 = base)" if fr else "Temporal window (flows; 0 = base)")
    axes.set_ylabel("ROC-AUC usurpation" if fr else "Spoofing ROC-AUC")
    axes.set_ylim(0.5, 1.0)
    axes.grid()
    axes.legend(loc="lower center", ncols=3, fontsize=7)
    _save(figure, path)


def attack_recall(results, path: Path, fr: bool = False) -> None:
    """C2 figure: spoofing ROC-AUC, base vs enriched features, per federated model (mean over the folds)."""
    mean = results.groupby(["model", "features"], sort=False)["AUC Spoofing"].mean().unstack("features")
    figure, axes = plt.subplots(figsize=(3.5, 2.6), layout="constrained")
    colors = {"base": SECONDARY_INK, "enriched": STYLES["Fed. MLP"][0]}
    names = {"base": "base", "enriched": "enrichi" if fr else "enriched"}
    width = 0.38
    for rank, feature_set in enumerate(("base", "enriched")):
        positions = np.arange(len(mean)) + (rank - 0.5) * width
        bars = axes.bar(positions, mean[feature_set], width, label=names[feature_set], color=colors[feature_set], edgecolor="white", linewidth=1)
        axes.bar_label(bars, [f"{v:.2f}".lstrip("0") for v in mean[feature_set]], fontsize=6, color=SECONDARY_INK, padding=1)
    axes.set_xticks(range(len(mean)), [m.replace("Fed. ", "") for m in mean.index], color=INK)
    axes.tick_params(axis="x", length=0)
    axes.set_ylim(0, 1.0)
    axes.set_ylabel("ROC-AUC usurpation" if fr else "Spoofing ROC-AUC")
    axes.grid(axis="y")
    axes.legend(loc="lower right", fontsize=7)
    _save(figure, path)
