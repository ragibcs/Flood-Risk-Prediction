"""
Evaluation helpers: metric computation and the standard set of diagnostic
figures used throughout the report.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from . import config as C

POS_LABEL = 1


# --------------------------------------------------------------------------- #
# Classification metrics
# --------------------------------------------------------------------------- #
def classification_metrics(y_true, y_pred, y_proba=None) -> dict[str, float]:
    """Full metric bundle for a binary classifier."""
    out: dict[str, float] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "kappa": cohen_kappa_score(y_true, y_pred),
    }
    if y_proba is not None:
        y_proba = np.asarray(y_proba)
        try:
            out["roc_auc"] = roc_auc_score(y_true, y_proba)
            out["pr_auc"] = average_precision_score(y_true, y_proba)
            out["log_loss"] = log_loss(y_true, y_proba, labels=[0, 1])
            out["brier"] = brier_score_loss(y_true, y_proba)
        except Exception:
            pass
    return out


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """MAE / MSE / RMSE / R^2 / MAPE bundle."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = mean_squared_error(y_true, y_pred)
    out = {
        "mae": mean_absolute_error(y_true, y_pred),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2_score(y_true, y_pred),
    }
    with np.errstate(divide="ignore", invalid="ignore"):
        mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, np.nan, y_true)))
    out["mape"] = float(np.nanmean(mape))
    return out


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(y_true, y_pred, title: str, path: Path, cmap: str = "Blues"):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    disp = ConfusionMatrixDisplay(cm, display_labels=["No high-risk flood", "High-risk flood"])
    disp.plot(ax=ax, cmap=cmap, colorbar=False, values_format="d")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    fig.tight_layout()
    fig.savefig(path, dpi=C.FIGURE_DPI)
    plt.close(fig)
    return cm


def plot_roc_curves(results: dict[str, tuple[np.ndarray, np.ndarray]], path: Path,
                     title: str = "ROC curves"):
    """`results` maps model name -> (y_true, y_score)."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    for name, (yt, ys) in results.items():
        fpr, tpr, _ = roc_curve(yt, ys)
        auc = roc_auc_score(yt, ys)
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.6, label="Random baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=C.FIGURE_DPI)
    plt.close(fig)


def plot_pr_curves(results: dict[str, tuple[np.ndarray, np.ndarray]], path: Path,
                   title: str = "Precision-Recall curves"):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    for name, (yt, ys) in results.items():
        precision, recall, _ = precision_recall_curve_safe(yt, ys)
        ap = average_precision_score(yt, ys)
        ax.plot(recall, precision, linewidth=2, label=f"{name} (AP = {ap:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=C.FIGURE_DPI)
    plt.close(fig)


def precision_recall_curve_safe(y_true, y_score):
    from sklearn.metrics import precision_recall_curve

    return precision_recall_curve(y_true, y_score)


def plot_learning_curve(estimator_fn, X, y, path: Path, title: str,
                        cv: int = 3, n_jobs: int = -1):
    from sklearn.model_selection import learning_curve

    sizes = np.linspace(0.1, 1.0, 6)
    train_sizes, train_scores, test_scores = learning_curve(
        estimator_fn(), X, y, cv=cv, n_jobs=n_jobs,
        scoring="roc_auc", train_sizes=sizes, shuffle=True, random_state=C.SEED,
    )
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    train_mean, train_std = train_scores.mean(1), train_scores.std(1)
    test_mean, test_std = test_scores.mean(1), test_scores.std(1)
    ax.plot(train_sizes, train_mean, "o-", color="#1f77b4", label="Training ROC-AUC")
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                    alpha=0.18, color="#1f77b4")
    ax.plot(train_sizes, test_mean, "s-", color="#d62728", label="Validation ROC-AUC")
    ax.fill_between(train_sizes, test_mean - test_std, test_mean + test_std,
                    alpha=0.18, color="#d62728")
    ax.set_xlabel("Training examples")
    ax.set_ylabel("ROC-AUC")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=C.FIGURE_DPI)
    plt.close(fig)
    return pd.DataFrame({"n_train": train_sizes, "train_auc": train_mean,
                         "test_auc": test_mean})


def plot_regression_diagnostics(y_true, y_pred, path: Path, title: str):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    resid = np.asarray(y_true) - np.asarray(y_pred)

    axes[0].scatter(y_true, y_pred, s=4, alpha=0.15, color="#1f77b4", edgecolors="none")
    lims = [min(np.min(y_true), np.min(y_pred)), max(np.max(y_true), np.max(y_pred))]
    axes[0].plot(lims, lims, "r--", linewidth=1.5)
    axes[0].set_xlabel("Actual Flood Probability")
    axes[0].set_ylabel("Predicted Flood Probability")
    axes[0].set_title("Predicted vs Actual", fontweight="bold")

    axes[1].hist(resid, bins=80, color="#2ca02c", edgecolor="none")
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1.2)
    axes[1].set_xlabel("Residual (actual - predicted)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual distribution", fontweight="bold")

    axes[2].scatter(y_true, resid, s=4, alpha=0.15, color="#9467bd", edgecolors="none")
    axes[2].axhline(0, color="black", linestyle="--", linewidth=1.2)
    axes[2].set_xlabel("Actual Flood Probability")
    axes[2].set_ylabel("Residual")
    axes[2].set_title("Residuals vs fitted", fontweight="bold")

    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=C.FIGURE_DPI)
    plt.close(fig)


def plot_model_comparison(df: pd.DataFrame, metric: str, path: Path, title: str,
                           higher_is_better: bool = True):
    import matplotlib.pyplot as plt

    plot_df = df.sort_values(metric, ascending=not higher_is_better).reset_index(drop=True)
    label_col = "model" if "model" in plot_df.columns else plot_df.columns[0]
    colors = plt.cm.viridis(np.linspace(0.25, 0.9, len(plot_df)))
    fig, ax = plt.subplots(figsize=(10, 5.6))
    bars = ax.barh(plot_df[label_col], plot_df[metric], color=colors, edgecolor="black",
                   linewidth=0.4)
    ax.set_xlabel(metric.replace("_", " ").upper())
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    best = plot_df[metric].max() if higher_is_better else plot_df[metric].min()
    for bar, val in zip(bars, plot_df[metric]):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                f" {val:.4f}", va="center", fontsize=8.5)
    ax.set_xlim(0, max(plot_df[metric].max() * 1.18, 0.001))
    fig.tight_layout()
    fig.savefig(path, dpi=C.FIGURE_DPI)
    plt.close(fig)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)
