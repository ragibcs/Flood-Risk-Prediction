"""
Experiment harness.

Trains every model in the zoo under a chosen class-imbalance strategy,
evaluates them on the held-out test split and stores a tidy results table
that drives every table and figure in the report.

The harness guarantees:
  * leakage-free preprocessing (everything lives inside the Pipeline);
  * identical train/test data for every model;
  * a recorded baseline row (majority-class / mean-predictor);
  * reproducible results (fixed seed everywhere).
"""
from __future__ import annotations

import time
import warnings
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor

from . import config as C
from . import evaluate as E
from . import features as FE
from .data_loader import load_canonical, train_test_split
from .models import classification_models, ensemble_models, regression_models
from .preprocess import build_preprocessor

warnings.filterwarnings("ignore")

from imblearn.pipeline import Pipeline as ImbPipeline  # noqa: E402
from imblearn.over_sampling import SMOTE  # noqa: E402
from imblearn.under_sampling import RandomUnderSampler  # noqa: E402


# --------------------------------------------------------------------------- #
@dataclass
class RunResult:
    model: str
    family: str
    strategy: str
    train_seconds: float
    n_train: int
    metrics: dict = field(default_factory=dict)
    notes: str = ""


# --------------------------------------------------------------------------- #
# Sampling / strategy helpers
# --------------------------------------------------------------------------- #
def apply_strategy(strategy: str, estimator, y=None, seed: int = C.SEED):
    """Return a cloned estimator configured for the requested imbalance treatment.

    * ``none``          - no resampling **and no class weighting**.
    * ``class_weight``  - inverse-frequency class weights in the estimator.
    * ``smote``         - Synthetic Minority Over-sampling inside the pipeline.
    * ``undersample``   - random under-sampling of the majority class.

    Different libraries expose the same idea under different names, so the
    treatment is applied through whichever parameter the estimator actually
    supports:

    ==================== ==========================================
    Estimator            Parameter used
    ==================== ==========================================
    scikit-learn         ``class_weight="balanced"``
    CatBoost             ``auto_class_weights="Balanced"``
    XGBoost              ``scale_pos_weight = n_negative / n_positive``
    ==================== ==========================================
    """
    est = clone(estimator)
    params = est.get_params()

    if strategy == "class_weight":
        if "class_weight" in params:
            est.set_params(class_weight="balanced")
        elif "auto_class_weights" in params:
            est.set_params(auto_class_weights="Balanced")
        elif "scale_pos_weight" in params:
            ratio = 1.0
            if y is not None:
                y = np.asarray(y)
                n_pos = int((y == 1).sum())
                n_neg = int((y == 0).sum())
                ratio = float(n_neg) / max(n_pos, 1)
            est.set_params(scale_pos_weight=ratio)
    elif strategy == "none":
        # The registry ships balanced-weighted variants; the "no treatment"
        # reference must genuinely be unweighted, otherwise the comparison
        # between strategies would be meaningless.
        if "class_weight" in params:
            est.set_params(class_weight=None)
        elif "auto_class_weights" in params:
            est.set_params(auto_class_weights=None)
        elif "scale_pos_weight" in params:
            est.set_params(scale_pos_weight=1.0)

    return est


def make_pipeline(
    estimator,
    strategy: str,
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale: bool,
    seed: int = C.SEED,
):
    """Build an (im)balanced pipeline with the preprocessing block."""
    pre = build_preprocessor(numeric_cols, categorical_cols, scale=scale)
    steps = [("preprocess", pre)]

    if strategy == "smote":
        steps.append(("smote", SMOTE(random_state=seed, sampling_strategy=0.5)))
    elif strategy == "undersample":
        steps.append(
            ("under", RandomUnderSampler(random_state=seed, sampling_strategy=0.5))
        )

    steps.append(("model", estimator))
    if strategy in {"smote", "undersample"}:
        return ImbPipeline(steps)
    from sklearn.pipeline import Pipeline

    return Pipeline(steps)


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #
def prepare_data(engineered: bool = True):
    """Return (train, test, feature_cols) with engineered features applied."""
    df = load_canonical()
    train, test = train_test_split(df)
    if engineered:
        train = FE.create_features(train)
        test = FE.create_features(test)
    feats = [c for c in train.columns
             if c not in {"id", C.TARGET, C.TARGET_REGRESSION}]
    return train, test, feats


def stratified_subsample(df: pd.DataFrame, n: int, seed: int = C.SEED) -> pd.DataFrame:
    """Stratified sub-sample that preserves the class balance."""
    if n >= len(df):
        return df
    pos = df[df[C.TARGET] == 1]
    neg = df[df[C.TARGET] == 0]
    pos_frac = len(pos) / len(df)
    n_pos = max(1, int(n * pos_frac))
    n_neg = min(len(neg), n - n_pos)
    n_pos = min(len(pos), n - n_neg)
    return pd.concat(
        [
            pos.sample(n_pos, random_state=seed),
            neg.sample(n_neg, random_state=seed),
        ]
    ).sample(frac=1.0, random_state=seed).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Classification sweep
# --------------------------------------------------------------------------- #
def run_classification_sweep(
    strategy: str = "class_weight",
    include: list[str] | None = None,
    include_ensemble: bool = True,
    sweep_size: int | None = None,
    verbose: bool = True,
    store_predictions: bool = False,
) -> pd.DataFrame:
    """Train and evaluate every classifier under one imbalance strategy.

    When ``store_predictions`` is set, the test-set scores of every model are
    written to ``artifacts/reports/test_predictions.npz`` so that the ROC and
    precision-recall figures can be drawn without refitting anything.
    """
    train, test, feats = prepare_data(engineered=True)
    numeric = [c for c in feats if pd.api.types.is_numeric_dtype(train[c])]
    categorical = [c for c in feats if c not in numeric]

    if sweep_size:
        train_used = stratified_subsample(train, sweep_size)
    else:
        train_used = train

    Xtr, ytr = train_used[feats], train_used[C.TARGET].astype(int)
    Xte, yte = test[feats], test[C.TARGET].astype(int)

    zoo = classification_models()
    if include_ensemble:
        zoo["stack"] = ensemble_models(zoo)
    if include:
        zoo = {k: v for k, v in zoo.items() if k in include}

    results: list[RunResult] = []
    predictions: dict[str, np.ndarray] = {}
    labels: dict[str, np.ndarray] = {}

    # ---------------- baseline ------------------------------------------- #
    t0 = time.time()
    base = DummyClassifier(strategy="most_frequent")
    base.fit(Xtr, ytr)
    bpred = base.predict(Xte)
    bprob = base.predict_proba(Xte)[:, 1]
    predictions["DummyClassifier"] = bprob
    results.append(
        RunResult(
            model="DummyClassifier (majority baseline)",
            family="Baseline",
            strategy=strategy,
            train_seconds=time.time() - t0,
            n_train=len(Xtr),
            metrics=E.classification_metrics(yte, bpred, bprob),
            notes="Reference floor - always predicts the majority class.",
        )
    )

    for key, spec in zoo.items():
        if verbose:
            print(f"  -> {spec.name:<32} [{spec.family}]", flush=True)

        use_train = Xtr
        use_y = ytr
        sample_size = getattr(spec, "sample_size", None) or C.SMALL_SAMPLE_SIZE
        if spec.needs_small_sample and len(Xtr) > sample_size:
            sub = stratified_subsample(train_used, sample_size)
            use_train, use_y = sub[feats], sub[C.TARGET].astype(int)

        est = apply_strategy(strategy, spec.estimator, y=use_y)
        pipe = make_pipeline(est, strategy, numeric, categorical, spec.scale)

        t0 = time.time()
        try:
            pipe.fit(use_train, use_y)
            pred = pipe.predict(Xte)
            proba = pipe.predict_proba(Xte)[:, 1] if hasattr(pipe, "predict_proba") else None
            metrics = E.classification_metrics(yte, pred, proba)
            notes = spec.notes
            if proba is not None:
                predictions[spec.name] = proba
                labels[spec.name] = pred
        except Exception as exc:  # pragma: no cover
            metrics = {"error": str(exc)}
            notes = f"FAILED: {exc}"
        elapsed = time.time() - t0

        results.append(
            RunResult(
                model=spec.name,
                family=spec.family,
                strategy=strategy,
                train_seconds=elapsed,
                n_train=len(use_train),
                metrics=metrics,
                notes=notes,
            )
        )

    table = pd.DataFrame(
        [
            {
                "model": r.model,
                "family": r.family,
                "strategy": r.strategy,
                "train_seconds": round(r.train_seconds, 2),
                "n_train": r.n_train,
                **r.metrics,
                "notes": r.notes,
            }
            for r in results
        ]
    )

    if store_predictions and predictions:
        out = C.REPORTS_DIR / "test_predictions.npz"
        np.savez_compressed(out, y_true=yte.to_numpy(),
                            labels=np.array(list(labels.values())),
                            label_keys=np.array(list(labels.keys())),
                            **predictions)
        print(f"    test predictions -> {out.name} ({len(predictions)} models)")

    return table


# --------------------------------------------------------------------------- #
# Regression sweep
# --------------------------------------------------------------------------- #
def run_regression_sweep(
    include: list[str] | None = None,
    sweep_size: int | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Train and evaluate the regression models on ``FloodProbability``."""
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

    train, test, feats = prepare_data(engineered=True)
    numeric = [c for c in feats if pd.api.types.is_numeric_dtype(train[c])]
    categorical = [c for c in feats if c not in numeric]

    train_used = stratified_subsample(train, sweep_size) if sweep_size else train
    Xtr, ytr = train_used[feats], train_used[C.TARGET_REGRESSION]
    Xte, yte = test[feats], test[C.TARGET_REGRESSION]

    zoo = regression_models()
    zoo["rf_reg"] = type(zoo["ridge"])(
        key="rf_reg",
        name="Random Forest Regressor",
        family="Tree-Based",
        estimator=RandomForestRegressor(
            n_estimators=250, min_samples_leaf=5, max_features="sqrt",
            n_jobs=-1, random_state=C.SEED,
        ),
    )
    zoo["gb_reg"] = type(zoo["ridge"])(
        key="gb_reg",
        name="Gradient Boosting Regressor",
        family="Boosting",
        estimator=GradientBoostingRegressor(
            n_estimators=250, learning_rate=0.08, max_depth=5,
            subsample=0.9, random_state=C.SEED,
        ),
    )
    if include:
        zoo = {k: v for k, v in zoo.items() if k in include}

    try:
        from lightgbm import LGBMRegressor

        zoo["lgbm_reg"] = type(zoo["ridge"])(
            key="lgbm_reg",
            name="LightGBM Regressor",
            family="Boosting",
            estimator=LGBMRegressor(
                n_estimators=800, learning_rate=0.05, num_leaves=127,
                subsample=0.9, subsample_freq=1, colsample_bytree=0.9,
                n_jobs=-1, random_state=C.SEED, verbose=-1,
            ),
        )
    except Exception:
        pass

    results: list[RunResult] = []

    t0 = time.time()
    base = DummyRegressor(strategy="mean")
    base.fit(Xtr, ytr)
    results.append(
        RunResult(
            model="DummyRegressor (mean baseline)",
            family="Baseline",
            strategy="none",
            train_seconds=time.time() - t0,
            n_train=len(Xtr),
            metrics=E.regression_metrics(yte, base.predict(Xte)),
            notes="Reference floor - always predicts the training mean.",
        )
    )

    for key, spec in zoo.items():
        if verbose:
            print(f"  -> {spec.name:<32} [{spec.family}]", flush=True)
        from sklearn.pipeline import Pipeline

        pre = build_preprocessor(numeric, categorical, scale=spec.scale)
        pipe = Pipeline([("preprocess", pre), ("model", clone(spec.estimator))])
        t0 = time.time()
        try:
            pipe.fit(Xtr, ytr)
            pred = pipe.predict(Xte)
            metrics = E.regression_metrics(yte, pred)
            notes = spec.notes
        except Exception as exc:  # pragma: no cover
            metrics = {"error": str(exc)}
            notes = f"FAILED: {exc}"
        results.append(
            RunResult(
                model=spec.name,
                family=spec.family,
                strategy="none",
                train_seconds=time.time() - t0,
                n_train=len(Xtr),
                metrics=metrics,
                notes=notes,
            )
        )

    return pd.DataFrame(
        [
            {
                "model": r.model,
                "family": r.family,
                "train_seconds": round(r.train_seconds, 2),
                **r.metrics,
                "notes": r.notes,
            }
            for r in results
        ]
    )


# --------------------------------------------------------------------------- #
# Statistical significance
# --------------------------------------------------------------------------- #
def bootstrap_significance(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    metric: str = "roc_auc",
    n: int = C.N_BOOTSTRAP,
    seed: int = C.SEED,
) -> dict:
    """Paired bootstrap test on the difference in ROC-AUC between two models."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    diffs = []
    idx_all = np.arange(len(y_true))
    for _ in range(n):
        idx = rng.choice(idx_all, size=len(idx_all), replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        a = roc_auc_score(y_true[idx], pred_a[idx])
        b = roc_auc_score(y_true[idx], pred_b[idx])
        diffs.append(a - b)
    diffs = np.array(diffs)
    return {
        "metric": metric,
        "mean_difference": float(diffs.mean()),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "p_value_two_sided": float(
            2 * min((diffs >= 0).mean(), (diffs <= 0).mean())
        ),
        "n_bootstrap": len(diffs),
    }


# --------------------------------------------------------------------------- #
# Feature-engineering ablation
# --------------------------------------------------------------------------- #
def run_feature_ablation(
    model_key: str = "lgbm",
    strategy: str = "class_weight",
    sweep_size: int | None = None,
    selected_features: list[str] | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compare feature sets to isolate the contribution of the engineered
    features and of the selection step.

    Feature sets
    ------------
    ``raw``             the 20 published indicators only
    ``engineered``      the 8 domain features only
    ``raw + engineered``all 28 features (the configuration used everywhere)
    ``selected``        the RFE-selected subset
    """
    from .models import classification_models

    train, test, feats = prepare_data(engineered=True)
    train_used = stratified_subsample(train, sweep_size) if sweep_size else train
    Xte, yte = test[feats], test[C.TARGET].astype(int)

    zoo = classification_models()
    spec = zoo[model_key]

    raw = [c for c in feats if c in C.RAW_FEATURES]
    engineered = [c for c in feats if c in C.ENGINEERED_FEATURES]
    sets = {
        "raw only (20)": raw,
        "engineered only (8)": engineered,
        "raw + engineered (28)": raw + engineered,
    }
    if selected_features:
        sets["RFE-selected subset"] = [c for c in selected_features if c in feats]

    rows = []
    for label, cols in sets.items():
        if not cols:
            continue
        if verbose:
            print(f"  -> ablation: {label}", flush=True)
        numeric = [c for c in cols if pd.api.types.is_numeric_dtype(train[c])]
        categorical = [c for c in cols if c not in numeric]
        est = apply_strategy(strategy, spec.estimator)
        pipe = make_pipeline(est, strategy, numeric, categorical, spec.scale)
        t0 = time.time()
        pipe.fit(train_used[cols], train_used[C.TARGET].astype(int))
        pred = pipe.predict(Xte[cols])
        proba = pipe.predict_proba(Xte[cols])[:, 1]
        m = E.classification_metrics(yte, pred, proba)
        rows.append({
            "feature_set": label,
            "n_features": len(cols),
            "accuracy": m.get("accuracy"),
            "precision": m.get("precision"),
            "recall": m.get("recall"),
            "f1": m.get("f1"),
            "roc_auc": m.get("roc_auc"),
            "train_seconds": round(time.time() - t0, 2),
        })

    df = pd.DataFrame(rows)
    df.to_csv(C.REPORTS_DIR / "feature_ablation.csv", index=False)
    return df
