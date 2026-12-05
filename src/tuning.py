"""
Hyper-parameter tuning.

Three models from three different families are tuned with a randomised search
(the search space is too large for an exhaustive grid on boosting models),
and every model is additionally tuned with an exhaustive grid.  Results before
and after tuning are always reported side by side.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, GridSearchCV

from . import config as C
from . import evaluate as E
from .experiment import (apply_strategy, make_pipeline, prepare_data,
                         stratified_subsample)
from .models import classification_models

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------- #
# Search spaces
# --------------------------------------------------------------------------- #
PARAM_GRIDS: dict[str, tuple[dict, str]] = {
    # Focused grids are used in preference to sprawling ones: with a fixed
    # CV budget a smaller, better-chosen space explores more of the
    # promising region than an exhaustive sweep of a large one.
    "rf": (
        {
            "model__n_estimators": [200, 350],
            "model__max_depth": [12, 18],
            "model__min_samples_leaf": [2, 10],
            "model__max_features": ["sqrt"],
        },
        "grid",
    ),
    "xgb": (
        {
            "model__n_estimators": [250, 450, 600],
            "model__learning_rate": [0.04, 0.07, 0.10],
            "model__max_depth": [4, 6, 8],
            "model__min_child_weight": [1, 5, 10],
            "model__subsample": [0.75, 0.9, 1.0],
            "model__colsample_bytree": [0.75, 0.9, 1.0],
            "model__reg_lambda": [0.5, 1.0, 5.0],
        },
        "random",
    ),
    "lgbm": (
        {
            "model__n_estimators": [250, 450, 600],
            "model__learning_rate": [0.04, 0.07, 0.10],
            "model__num_leaves": [31, 63],
            "model__max_depth": [-1, 8, 12],
            "model__min_child_samples": [20, 50, 100],
            "model__subsample": [0.75, 0.9, 1.0],
            "model__colsample_bytree": [0.75, 0.9, 1.0],
        },
        "random",
    ),
    "svc": (
        {
            "model__C": [1.0, 5.0, 15.0],
            "model__gamma": ["scale", 0.02],
            "model__kernel": ["rbf"],
        },
        "grid",
    ),
    "mlp": (
        {
            "model__hidden_layer_sizes": [
                (128,), (128, 64), (128, 64, 32),
            ],
            "model__activation": ["relu", "tanh"],
            "model__alpha": [1e-4, 1e-3, 1e-2],
            "model__learning_rate_init": [3e-4, 1e-3],
        },
        "random",
    ),
    "gb": (
        {
            "model__n_estimators": [200, 400],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [3, 5],
            "model__subsample": [0.85, 1.0],
        },
        "grid",
    ),
    "logreg": (
        {
            "model__C": [0.01, 0.1, 1.0, 10.0],
            "model__penalty": ["l2"],
            "model__solver": ["lbfgs"],
        },
        "grid",
    ),
    "cat": (
        {
            "model__iterations": [250, 450, 600],
            "model__learning_rate": [0.04, 0.07, 0.10],
            "model__depth": [5, 6, 7],
            "model__l2_leaf_reg": [1.0, 3.0, 10.0],
            "model__random_strength": [0, 0.5, 1.0],
        },
        "random",
    ),
}


# --------------------------------------------------------------------------- #
def _search(pipe, grid: dict, method: str, cv, X, y, seed: int, n_jobs: int = 1):
    if method == "grid":
        search = GridSearchCV(
            pipe, grid, cv=cv, scoring="roc_auc", n_jobs=n_jobs,
            refit=True, return_train_score=True, error_score="raise",
        )
    else:
        search = RandomizedSearchCV(
            pipe, grid, n_iter=C.RANDOM_SEARCH_ITERATIONS, cv=cv,
            scoring="roc_auc", n_jobs=n_jobs, random_state=seed, refit=True,
            return_train_score=True, error_score="raise",
        )
    search.fit(X, y)
    return search


_PREPARED_CACHE: tuple | None = None


def _get_prepared():
    global _PREPARED_CACHE
    if _PREPARED_CACHE is None:
        _PREPARED_CACHE = prepare_data(engineered=True)
    return _PREPARED_CACHE


def tune_model(
    key: str,
    strategy: str = "class_weight",
    sweep_size: int = 120_000,
    cv: int = C.GRID_SEARCH_CV,
    seed: int = C.SEED,
    verbose: bool = True,
) -> dict:
    """Tune one model and return before/after metrics plus best parameters."""
    zoo = classification_models()
    if key not in zoo:
        raise KeyError(f"Unknown model '{key}'. Available: {sorted(zoo)}")
    spec = zoo[key]
    grid, method = PARAM_GRIDS[key]

    train, test, feats = _get_prepared()
    numeric = [c for c in feats if pd.api.types.is_numeric_dtype(train[c])]
    categorical = [c for c in feats if c not in numeric]

    train_used = stratified_subsample(train, min(sweep_size, len(train)))
    Xtr, ytr = train_used[feats], train_used[C.TARGET].astype(int)

    test_cap = 25_000 if spec.needs_small_sample else 60_000
    test_used = stratified_subsample(test, min(test_cap, len(test)))
    Xte, yte = test_used[feats], test_used[C.TARGET].astype(int)

    if spec.needs_small_sample:
        small_cap = min(C.SMALL_SAMPLE_SIZE, 12_000 if key == "svc" else 20_000)
        train_used = stratified_subsample(train_used, small_cap)
        Xtr, ytr = train_used[feats], train_used[C.TARGET].astype(int)

    # ---- before tuning ------------------------------------------------- #
    base_est = apply_strategy(strategy, spec.estimator, y=ytr)
    base_pipe = make_pipeline(base_est, strategy, numeric, categorical, spec.scale)
    t0 = time.time()
    base_pipe.fit(Xtr, ytr)
    base_time = time.time() - t0
    base_pred = base_pipe.predict(Xte)
    base_proba = base_pipe.predict_proba(Xte)[:, 1]
    before = E.classification_metrics(yte, base_pred, base_proba)

    # ---- search --------------------------------------------------------- #
    tuned_est = apply_strategy(strategy, spec.estimator, y=ytr)
    # Search the SVM without Platt scaling (much cheaper); the final model is
    # refitted with probability=True below.
    if key == "svc" and C.SVM_SEARCH_WITHOUT_PROBABILITY:
        try:
            tuned_est.set_params(probability=False)
        except ValueError:
            pass
    tuned_pipe = make_pipeline(tuned_est, strategy, numeric, categorical, spec.scale)

    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    if verbose:
        print(f"[tune] {spec.name}: {method} search over {len(grid)} hyper-parameters", flush=True)
    # Estimators that already parallelize across all CPU threads internally
    # run with n_jobs=1 at the CV level to prevent nested oversubscription.
    cv_jobs = 1 if key in {"rf", "xgb", "lgbm", "cat"} else 4
    t0 = time.time()
    search = _search(tuned_pipe, grid, method, splitter, Xtr, ytr, seed, n_jobs=cv_jobs)
    search_time = time.time() - t0

    # ---- refit the winning configuration for the final evaluation ------- #
    if key == "svc" and C.SVM_SEARCH_WITHOUT_PROBABILITY:
        final_est = apply_strategy(strategy, spec.estimator, y=ytr)
        final_est.set_params(probability=True)
        for k, v in search.best_params_.items():
            if k.startswith("model__"):
                final_est.set_params(**{k[len("model__"):]: v})
        final_pipe = make_pipeline(final_est, strategy, numeric, categorical,
                                   spec.scale)
        final_pipe.fit(Xtr, ytr)
        best = final_pipe
    else:
        best = search.best_estimator_

    pred = best.predict(Xte)
    proba = best.predict_proba(Xte)[:, 1]
    after = E.classification_metrics(yte, pred, proba)

    cv_results = pd.DataFrame(search.cv_results_)
    cv_results = cv_results.sort_values("mean_test_score", ascending=False)

    result = {
        "model": spec.name,
        "model_key": key,
        "family": spec.family,
        "strategy": strategy,
        "search": method,
        "n_iter": C.RANDOM_SEARCH_ITERATIONS if method == "random" else len(cv_results),
        "cv_folds": cv,
        "n_train": len(Xtr),
        "best_params": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                        for k, v in search.best_params_.items()},
        "best_cv_roc_auc": float(search.best_score_),
        "before": before,
        "after": after,
        "fit_seconds_before": round(base_time, 2),
        "search_seconds": round(search_time, 2),
        "improvement_roc_auc": after.get("roc_auc", 0) - before.get("roc_auc", 0),
        "improvement_f1": after.get("f1", 0) - before.get("f1", 0),
    }
    if verbose:
        print(f"    before ROC-AUC {before.get('roc_auc', float('nan')):.4f} "
              f"-> after {after.get('roc_auc', float('nan')):.4f} "
              f"({search_time:.1f}s)", flush=True)

    cv_results.head(25).to_csv(
        C.REPORTS_DIR / f"tuning_cv_results_{key}.csv", index=False
    )
    return result


def tune_all(
    keys: list[str] | None = None,
    strategy: str = "class_weight",
    sweep_size: int = C.TUNING_SAMPLE_SIZE,
    cv: int = C.GRID_SEARCH_CV,
) -> pd.DataFrame:
    """Tune several models and persist the comparison table."""
    keys = keys or ["rf", "xgb", "lgbm", "svc", "mlp"]
    results = []
    for key in keys:
        try:
            results.append(tune_model(key, strategy=strategy, sweep_size=sweep_size, cv=cv))
        except Exception as exc:  # pragma: no cover
            print(f"    !! tuning failed for {key}: {exc}")
    df = pd.DataFrame(results)
    df.to_csv(C.REPORTS_DIR / "tuning_summary.csv", index=False)
    with open(C.REPORTS_DIR / "tuning_summary.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=str)
    return df


def plot_tuning_comparison(df: pd.DataFrame, path: Path) -> None:
    """Before/after ROC-AUC and F1 for every tuned model."""
    import ast
    import matplotlib.pyplot as plt

    def _extract(col, metric):
        return col.apply(
            lambda d: (ast.literal_eval(d) if isinstance(d, str) else d).get(metric, np.nan)
        )

    metrics = [("roc_auc", "ROC-AUC"), ("f1", "F1-score")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (metric, label) in zip(axes, metrics):
        x = np.arange(len(df))
        width = 0.38
        ax.bar(x - width / 2, df[f"before_{metric}"] if f"before_{metric}" in df
               else _extract(df["before"], metric),
               width, label="Before tuning", color="#8FA9C4", edgecolor="black",
               linewidth=0.5)
        ax.bar(x + width / 2, df[f"after_{metric}"] if f"after_{metric}" in df
               else _extract(df["after"], metric),
               width, label="After tuning", color="#C44E52", edgecolor="black",
               linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(df["model"], rotation=20, ha="right", fontsize=9)
        ax.set_ylabel(label)
        ax.set_title(f"{label}: before vs after hyper-parameter tuning",
                     fontsize=12, fontweight="bold")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=C.FIGURE_DPI)
    plt.close(fig)
