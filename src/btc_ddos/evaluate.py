"""Metrics (Section VI-A) and report figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_recall_fscore_support, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from . import config  # noqa: E402

# Validated categorical palette (fixed order, one colour per model)
COLORS = {"cnn": "#2a78d6", "lstm": "#eb6834", "hybrid": "#1baf7a",
          "random_forest": "#eda100", "lstm_autoencoder": "#e87ba4"}
LABELS = {"cnn": "CNN", "lstm": "LSTM", "hybrid": "Hybrid CNN-LSTM",
          "random_forest": "Random Forest", "lstm_autoencoder": "LSTM Autoencoder"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e7e6e2"

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "axes.titleweight": "bold",
    "axes.titlesize": 12, "legend.frameon": False,
})


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                    threshold: float = 0.5) -> dict:
    """Overall + per-class precision / recall / F1 / accuracy (Table III layout)."""
    y_pred = (y_prob >= threshold).astype(int)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan"),
        "threshold": threshold,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "per_class": {
            config.CLASS_NAMES[i]: {"precision": p[i], "recall": r[i], "f1": f[i], "support": int(s[i])}
            for i in range(2)
        },
    }
    return _to_builtin(out)


def _to_builtin(obj):
    if isinstance(obj, dict):
        return {k: _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_chi2_scores(scores: dict[str, float], selected: list[str], path: Path) -> None:
    names = list(scores)[::-1]
    vals = [scores[n] for n in names]
    colors = [COLORS["cnn"] if n in selected else "#c3c2b7" for n in names]
    fig, ax = plt.subplots(figsize=(7, 0.38 * len(names) + 1.2))
    ax.barh(names, vals, color=colors, height=0.7)
    ax.grid(axis="y", visible=False)
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:,.0f}", va="center", fontsize=8.5, color=INK2)
    ax.set_xlabel("chi-square score (SelectKBest)")
    ax.set_title("Feature selection - chi-square scores", loc="left", pad=22)
    ax.text(0, 1.015, f"blue = selected (top {len(selected)})   grey = dropped",
            transform=ax.transAxes, fontsize=8.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(history: dict, name: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    epochs = np.arange(1, len(history["loss"]) + 1)
    c = COLORS.get(name, INK)
    for ax, key, title in [(axes[0], "accuracy", "Accuracy"), (axes[1], "loss", "Loss")]:
        ax.plot(epochs, history[key], color=c, lw=2, label="train")
        ax.plot(epochs, history[f"val_{key}"], color=c, lw=2, ls="--", label="validation")
        ax.set_title(f"{LABELS.get(name, name)} - {title}", loc="left")
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm: list[list[int]], name: str, path: Path) -> None:
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else INK, fontsize=12)
    ax.set_xticks([0, 1], config.CLASS_NAMES)
    ax.set_yticks([0, 1], config.CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{LABELS.get(name, name)}", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    for name, (y, prob) in curves.items():
        fpr, tpr, _ = roc_curve(y, prob)
        auc = roc_auc_score(y, prob)
        ax.plot(fpr, tpr, lw=2, color=COLORS.get(name, INK),
                label=f"{LABELS.get(name, name)} (AUC {auc:.4f})")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (test set)", loc="left")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(results: dict[str, dict], path: Path) -> None:
    metrics = ["accuracy", "precision", "recall", "f1"]
    names = list(results)
    x = np.arange(len(metrics))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    lows = []
    for i, n in enumerate(names):
        vals = [results[n][m] for m in metrics]
        lows.append(min(vals))
        bars = ax.bar(x + (i - (len(names) - 1) / 2) * w, vals, w * 0.92,
                      color=COLORS.get(n, INK), label=LABELS.get(n, n))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center",
                    va="bottom", fontsize=7, color=INK2, rotation=90)
    ax.set_xticks(x, [m.capitalize() if m != "f1" else "F1-score" for m in metrics])
    ax.set_ylim(max(0.0, min(lows) - 0.05), 1.012)
    ax.grid(axis="x", visible=False)
    ax.set_title("Model comparison on the held-out 20% test set", loc="left")
    ax.legend(ncol=len(names), loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
