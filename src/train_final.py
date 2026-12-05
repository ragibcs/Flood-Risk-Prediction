"""
Final model training.

Takes the winning configuration from the comparison sweep / tuning stage,
retrains it on the **full** training split (the sweep itself uses a stratified
sub-sample for tractable runtime), evaluates it once on the untouched test
split and serialises everything the Streamlit application needs.
"""
from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from . import config as C
from . import evaluate as E
from . import features as FE
from .data_loader import load_canonical, train_test_split
from .experiment import apply_strategy, make_pipeline, prepare_data
from .models import classification_models, ensemble_models, regression_models

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------- #
def _feature_reference() -> pd.DataFrame:
    """Per-feature min / max / median / unique count for the app's UI."""
    df = load_canonical()
    eng = FE.create_features(df)
    rows = []
    for col in C.RAW_FEATURES + C.ENGINEERED_FEATURES:
        if col not in eng.columns:
            continue
        s = pd.to_numeric(eng[col], errors="coerce")
        rows.append({
            "feature": col,
            "min": float(s.min()),
            "max": float(s.max()),
            "median": float(s.median()),
            "mean": float(s.mean()),
            "std": float(s.std()),
            "n_unique": int(s.nunique()),
            "is_engineered": col in C.ENGINEERED_FEATURES,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def train_final_classifier(
    model_key: str = "lgbm",
    strategy: str = "class_weight",
    test_size: float = C.TEST_SIZE,
    seed: int = C.SEED,
) -> dict:
    """Train the final binary classifier and persist it."""
    train, test, feats = prepare_data(engineered=True)
    numeric = [c for c in feats if pd.api.types.is_numeric_dtype(train[c])]
    categorical = [c for c in feats if c not in numeric]

    zoo = classification_models()
    if model_key == "stack":
        spec = ensemble_models(zoo)
    else:
        spec = zoo[model_key]

    est = apply_strategy(strategy, spec.estimator, y=train[C.TARGET])
    if model_key == "svc":
        # the deployed SVM must expose calibrated probabilities
        est.set_params(probability=True)

    pipe = make_pipeline(est, strategy, numeric, categorical, spec.scale)
    print(f"[final] training {spec.name} ({spec.family}) on {len(train):,} rows")
    pipe.fit(train[feats], train[C.TARGET].astype(int))

    pred = pipe.predict(test[feats])
    proba = pipe.predict_proba(test[feats])[:, 1]
    metrics = E.classification_metrics(test[C.TARGET], pred, proba)
    print(f"[final] test metrics: " + ", ".join(
        f"{k}={v:.4f}" for k, v in metrics.items()))

    joblib.dump(pipe, C.CLASSIFIER_FILE)

    # ---- SHAP-friendly copies of the train/test frames ------------------- #
    train.to_parquet(C.PROCESSED_DIR / "app_train_features.parquet", index=False)
    test.to_parquet(C.PROCESSED_DIR / "app_test_features.parquet", index=False)

    return {
        "model_key": model_key,
        "model_name": spec.name,
        "family": spec.family,
        "strategy": strategy,
        "metrics": metrics,
        "n_train": len(train),
        "n_test": len(test),
        "features": feats,
        "numeric_features": numeric,
        "categorical_features": categorical,
    }


def train_final_regressor(
    model_key: str = "lgbm_reg",
    seed: int = C.SEED,
) -> dict:
    """Train the final continuous-risk regressor and persist it."""
    from sklearn.base import clone
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.pipeline import Pipeline

    train, test, feats = prepare_data(engineered=True)
    numeric = [c for c in feats if pd.api.types.is_numeric_dtype(train[c])]
    categorical = [c for c in feats if c not in numeric]

    if model_key == "rf_reg":
        est = RandomForestRegressor(n_estimators=400, min_samples_leaf=5,
                                     max_features="sqrt", n_jobs=-1,
                                     random_state=seed)
        name = "Random Forest Regressor"
    elif model_key == "gb_reg":
        est = GradientBoostingRegressor(n_estimators=400, learning_rate=0.08,
                                        max_depth=6, subsample=0.9,
                                        random_state=seed)
        name = "Gradient Boosting Regressor"
    elif model_key == "lgbm_reg":
        from lightgbm import LGBMRegressor

        est = LGBMRegressor(n_estimators=800, learning_rate=0.05, num_leaves=127,
                            subsample=0.9, subsample_freq=1, colsample_bytree=0.9,
                            n_jobs=-1, random_state=seed, verbose=-1)
        name = "LightGBM Regressor"
    elif model_key == "xgb_reg":
        from xgboost import XGBRegressor

        est = XGBRegressor(n_estimators=800, learning_rate=0.05, max_depth=8,
                           subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                           tree_method="hist", n_jobs=-1, random_state=seed)
        name = "XGBoost Regressor"
    else:
        est = regression_models()[model_key].estimator
        name = model_key

    from .preprocess import build_preprocessor

    pipe = Pipeline([
        ("preprocess", build_preprocessor(numeric, categorical, scale=False)),
        ("model", clone(est)),
    ])
    print(f"[final] training {name} on {len(train):,} rows")
    pipe.fit(train[feats], train[C.TARGET_REGRESSION])

    pred = pipe.predict(test[feats])
    metrics = E.regression_metrics(test[C.TARGET_REGRESSION], pred)
    print(f"[final] regression metrics: " + ", ".join(
        f"{k}={v:.5f}" for k, v in metrics.items()))

    joblib.dump(pipe, C.REGRESSOR_FILE)
    return {"model_key": model_key, "model_name": name, "metrics": metrics,
            "n_train": len(train)}


# --------------------------------------------------------------------------- #
def save_metadata(clf_meta: dict, reg_meta: dict | None = None) -> dict:
    """Write the JSON payload consumed by the Streamlit application."""
    ref = _feature_reference()
    ref.to_csv(C.REPORTS_DIR / "feature_reference.csv", index=False)

    meta = {
        "project": "Flood Risk Prediction & Early-Warning System",
        "course": "CSE431 - Machine Learning",
        "dataset": C.DATASET_SOURCE,
        "risk_threshold": C.RISK_THRESHOLD,
        "target": C.TARGET,
        "target_regression": C.TARGET_REGRESSION,
        "raw_features": C.RAW_FEATURES,
        "engineered_features": C.ENGINEERED_FEATURES,
        "classifier": clf_meta,
        "regressor": reg_meta,
        "feature_reference": ref.to_dict(orient="records"),
        "seed": C.SEED,
    }
    with open(C.METADATA_FILE, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, default=str)
    print(f"[final] metadata written to {C.METADATA_FILE}")
    return meta


def build_all(model_key: str = "lgbm", strategy: str = "class_weight") -> dict:
    clf = train_final_classifier(model_key, strategy)
    reg = train_final_regressor("lgbm_reg")
    meta = save_metadata(clf, reg)
    return meta
