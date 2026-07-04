"""
train.py
========
End-to-end training pipeline entry point.

    python -m src.train                 # uses data/diabetes_dataset.csv
    python -m src.train --data-path X.csv --quick

Stages:
    1. Load & preprocess the dataset (preprocess.DataPreprocessor)
    2. Balance classes with custom SMOTE-Tomek (balancing.SMOTETomek)
    3. Train/test split
    4. Train all 8 models with default ("baseline") hyperparameters
    5. Optimise each model's hyperparameters with GWO
       (feature_selection.GreyWolfOptimizer)
    6. Compare baseline vs GWO-optimised results
    7. Persist the best-performing model + preprocessing artifacts to
       saved_models/, plus metrics.json for the Streamlit app / evaluate.py
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
    auc,
)
from sklearn.model_selection import train_test_split

from src.balancing import SMOTETomek
from src.feature_selection import GreyWolfOptimizer
from src.models import build_model_registry
from src.preprocess import DataPreprocessor
from src.utils import (
    DEFAULT_DATASET_PATH,
    ENCODERS_FILENAME,
    FEATURE_NAMES_FILENAME,
    BASELINE_METRICS_FILENAME,
    METRICS_FILENAME,
    MODEL_FILENAME,
    RANDOM_STATE,
    SAVED_MODELS_DIR,
    SCALER_FILENAME,
    TEST_SIZE,
    ensure_dirs,
    get_logger,
    save_joblib,
    save_json,
    set_global_seed,
)

logger = get_logger(__name__)


def evaluate_model(model: Any, X_tr, y_tr, X_te, y_te) -> Dict[str, Any]:
    """Fit a model and compute the standard set of classification metrics."""
    model.fit(X_tr, y_tr)
    train_pred = model.predict(X_tr)
    test_pred = model.predict(X_te)
    test_prob = model.predict_proba(X_te)[:, 1]
    return {
        "train_acc": float(accuracy_score(y_tr, train_pred)),
        "test_acc": float(accuracy_score(y_te, test_pred)),
        "precision": float(precision_score(y_te, test_pred, zero_division=0)),
        "recall": float(recall_score(y_te, test_pred, zero_division=0)),
        "f1": float(f1_score(y_te, test_pred, zero_division=0)),
        "y_pred": test_pred,
        "y_prob": test_prob,
        "model": model,
    }


def run_pipeline(
    data_path: Path = DEFAULT_DATASET_PATH,
    quick: bool = False,
    n_wolves: int | None = None,
    max_iter: int | None = None,
) -> Dict[str, Any]:
    """Run the full training pipeline and persist all artifacts.

    Args:
        data_path: Path to the raw diabetes CSV.
        quick: If True, use a tiny GWO budget (useful for smoke-testing
            the pipeline / CI, not for producing publishable results).
        n_wolves / max_iter: Explicit overrides for the GWO budget.
    """
    set_global_seed(RANDOM_STATE)
    ensure_dirs()
    t0 = time.time()

    # ---------------------------------------------------------------- #
    # 1) Load + preprocess
    # ---------------------------------------------------------------- #
    preprocessor = DataPreprocessor()
    df = preprocessor.load_csv(data_path)
    X, y = preprocessor.fit_transform(df)

    # ---------------------------------------------------------------- #
    # 2) Balance classes
    # ---------------------------------------------------------------- #
    balancer = SMOTETomek(random_state=RANDOM_STATE)
    X_bal, y_bal = balancer.fit_resample(X, y)

    # ---------------------------------------------------------------- #
    # 3) Train / test split
    # ---------------------------------------------------------------- #
    X_train, X_test, y_train, y_test = train_test_split(
        X_bal, y_bal, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_bal
    )
    logger.info("Train size=%d  Test size=%d", len(X_train), len(X_test))

    # ---------------------------------------------------------------- #
    # 4) Baseline training (default hyperparameters)
    # ---------------------------------------------------------------- #
    registry = build_model_registry(random_state=RANDOM_STATE)
    baseline_results: Dict[str, Any] = {}
    logger.info("Training %d baseline models...", len(registry))
    for name, spec in registry.items():
        baseline_results[name] = evaluate_model(
            spec.default_model, X_train, y_train, X_test, y_test
        )
        logger.info(
            "[baseline] %-22s test_acc=%.4f f1=%.4f",
            name, baseline_results[name]["test_acc"], baseline_results[name]["f1"],
        )

    # ---------------------------------------------------------------- #
    # 5) GWO hyperparameter optimisation
    # ---------------------------------------------------------------- #
    wolves = n_wolves if n_wolves is not None else (3 if quick else 10)
    iters = max_iter if max_iter is not None else (3 if quick else 20)

    X_gwo_tr, X_gwo_val, y_gwo_tr, y_gwo_val = train_test_split(
        X_train, y_train, test_size=0.20, random_state=RANDOM_STATE, stratify=y_train
    )

    gwo_results: Dict[str, Any] = {}
    gwo_best_params: Dict[str, np.ndarray] = {}
    convergence_history: Dict[str, list] = {}

    logger.info("Running GWO (%d wolves x %d iterations) on %d models...",
                wolves, iters, len(registry))
    for name, spec in registry.items():
        optimizer = GreyWolfOptimizer(n_wolves=wolves, max_iter=iters, random_state=RANDOM_STATE)
        best_params, best_val_accuracy, history = optimizer.optimize(
            spec.factory, spec.lower_bounds, spec.upper_bounds,
            X_gwo_tr, y_gwo_tr, X_gwo_val, y_gwo_val,
        )
        gwo_best_params[name] = best_params
        convergence_history[name] = history

        tuned_model = spec.factory(best_params)
        gwo_results[name] = evaluate_model(tuned_model, X_train, y_train, X_test, y_test)
        logger.info(
            "[gwo]      %-22s test_acc=%.4f f1=%.4f (val_acc=%.4f)",
            name, gwo_results[name]["test_acc"], gwo_results[name]["f1"], best_val_accuracy,
        )

    # ---------------------------------------------------------------- #
    # 6) Identify best model
    # ---------------------------------------------------------------- #
    best_name = max(gwo_results, key=lambda n: gwo_results[n]["test_acc"])
    best_result = gwo_results[best_name]
    logger.info("Best GWO model: %s (test_acc=%.4f)", best_name, best_result["test_acc"])

    # ---------------------------------------------------------------- #
    # 7) Persist artifacts
    # ---------------------------------------------------------------- #
    save_joblib(best_result["model"], SAVED_MODELS_DIR / MODEL_FILENAME)
    save_joblib(preprocessor.scaler, SAVED_MODELS_DIR / SCALER_FILENAME)
    save_joblib(preprocessor.label_encoders, SAVED_MODELS_DIR / ENCODERS_FILENAME)
    save_json(preprocessor.feature_columns, SAVED_MODELS_DIR / FEATURE_NAMES_FILENAME)

    def _roc_auc(res: Dict[str, Any]) -> float:
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        return float(auc(fpr, tpr))

    metrics_payload = {
        "best_model_name": best_name,
        "best_model_params": {
            pname: float(val)
            for pname, val in zip(registry[best_name].param_names, gwo_best_params[best_name])
        },
        "test_labels": y_test.tolist(),
        "models": {
            name: {
                "baseline": {k: v for k, v in baseline_results[name].items()
                             if k not in ("model", "y_pred", "y_prob")},
                "gwo": {k: v for k, v in gwo_results[name].items()
                        if k not in ("model", "y_pred", "y_prob")},
                "gwo_y_pred": gwo_results[name]["y_pred"].tolist(),
                "gwo_y_prob": gwo_results[name]["y_prob"].tolist(),
                "gwo_roc_auc": _roc_auc(gwo_results[name]),
                "gwo_best_params": {
                    pname: float(val)
                    for pname, val in zip(registry[name].param_names, gwo_best_params[name])
                },
                "convergence_history": convergence_history[name],
            }
            for name in registry
        },
        "feature_columns": preprocessor.feature_columns,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    save_json(metrics_payload, SAVED_MODELS_DIR / METRICS_FILENAME)

    baseline_payload = {
        name: {k: v for k, v in baseline_results[name].items()
               if k not in ("model", "y_pred", "y_prob")}
        for name in registry
    }
    save_json(baseline_payload, SAVED_MODELS_DIR / BASELINE_METRICS_FILENAME)

    logger.info("Training complete in %.1fs. Artifacts saved to %s",
                time.time() - t0, SAVED_MODELS_DIR)
    return metrics_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Diabetes-GWO-ML-System pipeline.")
    parser.add_argument(
        "--data-path", type=str, default=str(DEFAULT_DATASET_PATH),
        help="Path to the raw diabetes CSV dataset.",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Use a small GWO budget (3 wolves x 3 iterations) for a fast smoke test.",
    )
    parser.add_argument("--n-wolves", type=int, default=None, help="Override GWO population size.")
    parser.add_argument("--max-iter", type=int, default=None, help="Override GWO iteration count.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        data_path=Path(args.data_path),
        quick=args.quick,
        n_wolves=args.n_wolves,
        max_iter=args.max_iter,
    )
