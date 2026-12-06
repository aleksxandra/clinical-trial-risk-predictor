"""Static evaluation figures for the README (ROC, precision-recall, reliability diagram).

Colours follow the project chart palette (validated for colour-vision deficiency): each model
keeps one colour across all figures; reference lines are grey and dashed, never a series colour.
Every series is also direct-labelled in the legend, and all numbers are repeated in README tables.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

SERIES_COLORS = {
    "final": "#257de0",  # blue: selected, calibrated model
    "logreg": "#f47230",  # orange: logistic regression baseline
    "uncalibrated": "#00b894",  # aqua: selected model before calibration
}
INK, INK_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "legend.frameon": False,
        "legend.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _new_axes(title: str, subtitle: str):
    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    fig.suptitle(title, x=0.125, ha="left", fontsize=12, fontweight="bold", color=INK)
    ax.set_title(subtitle, loc="left", fontsize=9, fontweight="normal", color=INK_SECONDARY)
    return fig, ax


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_roc(y, curves: dict[str, tuple[str, np.ndarray]], path: Path, subtitle: str) -> Path:
    """``curves``: key -> (label, predicted probabilities); key selects the colour."""
    fig, ax = _new_axes("ROC curve", subtitle)
    ax.plot([0, 1], [0, 1], ls="--", lw=1.2, color=AXIS, label="Chance (AUC 0.50)")
    for key, (label, p) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        ax.plot(fpr, tpr, lw=2, color=SERIES_COLORS[key], label=f"{label} (AUC {auc:.3f})")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="lower right")
    return _save(fig, path)


def plot_pr(y, curves: dict[str, tuple[str, np.ndarray]], path: Path, subtitle: str) -> Path:
    fig, ax = _new_axes("Precision-recall curve", subtitle)
    base = float(np.mean(y))
    ax.axhline(base, ls="--", lw=1.2, color=AXIS, label=f"Base rate ({base:.3f})")
    for key, (label, p) in curves.items():
        precision, recall, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        ax.plot(recall, precision, lw=2, color=SERIES_COLORS[key], label=f"{label} (AP {ap:.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper right")
    return _save(fig, path)


def plot_calibration(
    y, curves: dict[str, tuple[str, np.ndarray]], path: Path, subtitle: str, n_bins: int = 10
) -> Path:
    """Reliability diagram with quantile bins (equal number of trials per point)."""
    fig, ax = _new_axes("Calibration (reliability diagram)", subtitle)
    upper = 0.0
    for key, (label, p) in curves.items():
        observed, predicted = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
        upper = max(upper, observed.max(), predicted.max())
        ax.plot(
            predicted,
            observed,
            lw=2,
            marker="o",
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=1.5,
            color=SERIES_COLORS[key],
            label=label,
        )
    limit = min(1.0, round(upper + 0.05, 1))
    ax.plot([0, limit], [0, limit], ls="--", lw=1.2, color=AXIS, label="Perfect calibration")
    ax.set(
        xlabel="Mean predicted probability",
        ylabel="Observed share terminated/withdrawn",
        xlim=(0, limit),
        ylim=(0, limit),
    )
    ax.legend(loc="upper left")
    return _save(fig, path)
