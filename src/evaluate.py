"""
evaluate.py
===========
Generates every visualization used to report model performance, reading
from the metrics.json produced by train.py (so plots can be regenerated
without retraining):

    - Accuracy comparison (baseline vs GWO, all models)
    - Precision / Recall / F1 comparison (all models)
    - ROC curve (best model + all models overlay)
    - Confusion matrix (best model)
    - Feature importance (best model, if supported)
    - Correlation heatmap (requires the raw dataset)
    - Class distribution (requires the raw dataset)

Usage:
    python -m src.evaluate
    python -m src.evaluate --data-path data/diabetes_dataset.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")  # headless-safe backend for saving PNGs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve, auc

from src.preprocess import DataPreprocessor
from src.utils import (
    DEFAULT_DATASET_PATH,
    METRICS_FILENAME,
    SAVED_MODELS_DIR,
    SCREENSHOTS_DIR,
    TARGET_COLUMN,
    ensure_dirs,
    get_logger,
    load_json,
)

logger = get_logger(__name__)


def _save(fig, filename: str) -> None:
    out_path = SCREENSHOTS_DIR / filename
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


def plot_accuracy_comparison(metrics: Dict[str, Any]) -> None:
    names = list(metrics["models"].keys())
    baseline_acc = [metrics["models"][n]["baseline"]["test_acc"] for n in names]
    gwo_acc = [metrics["models"][n]["gwo"]["test_acc"] for n in names]

    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(x - width / 2, baseline_acc, width, label="Baseline", color="steelblue", alpha=0.85)
    ax.bar(x + width / 2, gwo_acc, width, label="GWO-Optimised", color="darkorange", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Test Accuracy — Baseline vs GWO-Optimised (All Models)", fontweight="bold")
    ax.set_ylim(0.4, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "accuracy_comparison.png")


def plot_precision_recall_f1(metrics: Dict[str, Any]) -> None:
    names = list(metrics["models"].keys())
    prec = [metrics["models"][n]["gwo"]["precision"] for n in names]
    rec = [metrics["models"][n]["gwo"]["recall"] for n in names]
    f1 = [metrics["models"][n]["gwo"]["f1"] for n in names]

    x = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, prec, width, label="Precision", color="steelblue", alpha=0.85)
    ax.bar(x, rec, width, label="Recall", color="darkorange", alpha=0.85)
    ax.bar(x + width, f1, width, label="F1-Score", color="mediumseagreen", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Score")
    ax.set_title("Precision / Recall / F1 — GWO-Optimised Models", fontweight="bold")
    ax.set_ylim(0.0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "precision_recall_f1_comparison.png")


def plot_roc_curves(metrics: Dict[str, Any]) -> None:
    y_test = np.array(metrics["test_labels"])
    best_name = metrics["best_model_name"]
    names = list(metrics["models"].keys())
    colors = plt.cm.tab10(np.linspace(0, 1, len(names)))

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, color in zip(names, colors):
        y_prob = np.array(metrics["models"][name]["gwo_y_prob"])
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        is_best = name == best_name
        ax.plot(
            fpr, tpr, color=color,
            lw=3.0 if is_best else 1.3,
            linestyle="-" if is_best else "--",
            label=f"{name} (AUC={roc_auc:.3f})" + ("  <- BEST" if is_best else ""),
        )
    ax.plot([0, 1], [0, 1], "k:", lw=0.9)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models (GWO-Optimised)", fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.2)
    _save(fig, "roc_curves_all_models.png")


def plot_confusion_matrix(metrics: Dict[str, Any]) -> None:
    y_test = np.array(metrics["test_labels"])
    best_name = metrics["best_model_name"]
    y_pred = np.array(metrics["models"][best_name]["gwo_y_pred"])

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=["No Diabetes", "Diabetes"]).plot(
        ax=ax, colorbar=True, cmap="Blues"
    )
    tn, fp, fn, tp = cm.ravel()
    ax.set_title(f"Confusion Matrix — {best_name} (GWO-Optimised)", fontweight="bold")
    fig.text(
        0.5, -0.05,
        f"TN={tn}  FP={fp}  FN={fn}  TP={tp}  |  "
        f"Sensitivity={tp / (tp + fn) * 100:.1f}%  Specificity={tn / (tn + fp) * 100:.1f}%",
        ha="center", fontsize=9, color="dimgray",
    )
    _save(fig, "confusion_matrix_best_model.png")


def plot_feature_importance(metrics: Dict[str, Any]) -> None:
    """Feature importance for the best model, if it exposes one."""
    from src.utils import MODEL_FILENAME, load_joblib

    model_path = SAVED_MODELS_DIR / MODEL_FILENAME
    if not model_path.exists():
        logger.warning("No saved model found; skipping feature importance plot.")
        return

    model = load_joblib(model_path)
    feature_cols = metrics["feature_columns"]

    importances = None
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "_rf") and hasattr(model._rf, "feature_importances_"):
        importances = np.asarray(model._rf.feature_importances_, dtype=float)

    if importances is None:
        logger.warning("Best model (%s) has no native feature_importances_; skipping.",
                        metrics["best_model_name"])
        return

    order = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([feature_cols[i] for i in order], importances[order], color="teal", alpha=0.85)
    ax.set_xlabel("Importance")
    ax.set_title(f"Feature Importance — {metrics['best_model_name']}", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    _save(fig, "feature_importance.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    numeric_df = df.copy()
    for col in numeric_df.columns:
        if numeric_df[col].dtype == object or str(numeric_df[col].dtype) == "category":
            numeric_df[col] = numeric_df[col].astype("category").cat.codes

    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Feature Correlation Heatmap", fontweight="bold")
    _save(fig, "correlation_heatmap.png")


def plot_class_distribution(df: pd.DataFrame) -> None:
    counts = df[TARGET_COLUMN].value_counts()
    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(counts.index.astype(str), counts.values,
                   color=["steelblue", "tomato"], alpha=0.85)
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, v, str(v),
                 ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel("Count")
    ax.set_title("Class Distribution — Raw Dataset", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "class_distribution.png")


def run_all(data_path: Path = DEFAULT_DATASET_PATH) -> None:
    ensure_dirs()
    metrics_path = SAVED_MODELS_DIR / METRICS_FILENAME
    metrics = load_json(metrics_path)

    plot_accuracy_comparison(metrics)
    plot_precision_recall_f1(metrics)
    plot_roc_curves(metrics)
    plot_confusion_matrix(metrics)
    plot_feature_importance(metrics)

    if Path(data_path).exists():
        df = DataPreprocessor.load_csv(data_path)
        plot_correlation_heatmap(df)
        plot_class_distribution(df)
    else:
        logger.warning(
            "Raw dataset not found at %s — skipping correlation heatmap "
            "and class distribution plots.", data_path,
        )

    logger.info("All visualizations saved to %s", SCREENSHOTS_DIR)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate evaluation visualizations.")
    parser.add_argument("--data-path", type=str, default=str(DEFAULT_DATASET_PATH))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_all(data_path=Path(args.data_path))
