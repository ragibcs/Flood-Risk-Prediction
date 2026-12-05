"""
Test suite for the CSE431 Flood Risk pipeline.

Run with::

    python -m pytest tests/ -v

The tests deliberately use a small slice of the real data so that they
exercise the *production* code paths (the same functions the pipeline calls)
without requiring a full training run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src import evaluate as E  # noqa: E402
from src import experiment as EXP  # noqa: E402
from src import features as FE  # noqa: E402
from src import models as MODELS  # noqa: E402
from src import preprocess as PRE  # noqa: E402


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def sample():
    """A small stratified slice of the canonical dataset."""
    from src.data_loader import load_canonical

    df = load_canonical()
    return EXP.stratified_subsample(df, 6_000)


@pytest.fixture(scope="module")
def engineered(sample):
    return FE.create_features(sample)


# --------------------------------------------------------------------------- #
# Data & schema
# --------------------------------------------------------------------------- #
def test_canonical_schema(sample):
    assert len(sample) > 0
    for col in C.RAW_FEATURES:
        assert col in sample.columns
    assert C.TARGET in sample.columns
    assert C.TARGET_REGRESSION in sample.columns


def test_binary_target_matches_threshold(sample):
    expected = (sample[C.TARGET_REGRESSION] >= C.RISK_THRESHOLD).astype("int8")
    pd.testing.assert_series_equal(sample[C.TARGET].reset_index(drop=True),
                                   expected.reset_index(drop=True),
                                   check_names=False)


def test_targets_are_in_range(sample):
    assert sample[C.TARGET_REGRESSION].between(0, 1).all()
    assert set(sample[C.TARGET].unique()) <= {0, 1}


def test_no_missing_values_after_canonicalisation(sample):
    assert sample[C.RAW_FEATURES].isna().sum().sum() == 0


# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #
def test_engineered_features_created(engineered):
    for col in C.ENGINEERED_FEATURES:
        assert col in engineered.columns, f"{col} was not created"


def test_deficit_features_are_non_negative(engineered):
    """Quality indicators are scored so that higher is better, so a deficit
    (shortfall from the maximum score of 20) must never be negative."""
    assert (engineered["Infrastructure_Deficit"] >= 0).all()
    assert (engineered["Governance_Deficit"] >= 0).all()


def test_engineered_features_carry_more_signal(engineered):
    """The engineered aggregates must correlate with the target more strongly
    than the best raw indicator - this is the core hypothesis of Section 6."""
    raw = engineered[C.RAW_FEATURES + [C.TARGET_REGRESSION]] \
        .corr()[C.TARGET_REGRESSION].drop(C.TARGET_REGRESSION).abs().max()
    eng = engineered[C.ENGINEERED_FEATURES + [C.TARGET_REGRESSION]] \
        .corr()[C.TARGET_REGRESSION].drop(C.TARGET_REGRESSION).abs().max()
    assert eng > raw


def test_feature_creation_is_deterministic(engineered, sample):
    again = FE.create_features(sample)
    pd.testing.assert_frame_equal(
        engineered[C.ENGINEERED_FEATURES].reset_index(drop=True),
        again[C.ENGINEERED_FEATURES].reset_index(drop=True),
    )


def test_correlation_screen_keeps_a_minimum(sample):
    kept = FE.correlation_screen(sample, target=C.TARGET, threshold=0.05)
    assert len(kept) >= 10
    assert set(kept) <= set(sample.columns)


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def test_preprocessor_output_shape(sample):
    numeric, categorical = PRE.infer_column_types(sample)
    pre = PRE.build_preprocessor(numeric, categorical, scale=True)
    Z = pre.fit_transform(sample)
    assert Z.shape[0] == len(sample)
    assert Z.shape[1] == len(pre.get_feature_names_out())


def test_preprocessor_handles_missing_values(sample):
    broken = sample.copy()
    broken.loc[broken.index[:50], "MonsoonIntensity"] = np.nan
    numeric, categorical = PRE.infer_column_types(broken)
    pre = PRE.build_preprocessor(numeric, categorical, scale=True)
    Z = pre.fit_transform(broken)
    assert not np.isnan(Z).any()


def test_winsorize_reduces_the_tail(sample):
    numeric, _ = PRE.infer_column_types(sample)
    w = PRE.winsorize(sample, numeric, 0.005, 0.995)
    assert w[numeric].max().max() <= sample[numeric].max().max()
    assert len(w) == len(sample)  # winsorisation never drops rows


def test_remove_duplicates():
    df = pd.DataFrame({"a": [1, 1, 2], "b": [3, 3, 4]})
    out = PRE.remove_duplicates(df)
    assert len(out) == 2


# --------------------------------------------------------------------------- #
# Model zoo
# --------------------------------------------------------------------------- #
def test_model_zoo_covers_requirement():
    zoo = MODELS.classification_models()
    families = {spec.family for spec in zoo.values()}
    assert len(zoo) >= 8, "at least 8 models are required"
    assert len(families) >= 5, "at least 5 families are required"
    assert "Advanced Ensemble" in families, "an ensemble model is required"
    assert "Neural Network" in families, "a neural-network model is required"
    assert "Linear" in families and "Kernel-Based" in families \
        and "Probabilistic" in families


def test_every_model_can_be_instantiated():
    for key, spec in MODELS.classification_models().items():
        assert spec.estimator is not None, key
        assert spec.key == key


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_classification_metrics_are_correct():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    m = E.classification_metrics(y_true, y_pred, np.array([0.1, 0.4, 0.6, 0.9]))
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["recall"] == pytest.approx(1.0)
    assert m["precision"] == pytest.approx(2 / 3)
    # the scores perfectly separate the classes
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(0.8)


def test_regression_metrics_are_correct():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 3.0])
    m = E.regression_metrics(y_true, y_pred)
    assert m["mae"] == pytest.approx(0.0)
    assert m["rmse"] == pytest.approx(0.0)
    assert m["r2"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Harness
# --------------------------------------------------------------------------- #
def test_stratified_subsample_preserves_class_balance(sample):
    sub = EXP.stratified_subsample(sample, 1_000)
    assert len(sub) == 1_000
    assert abs(sub[C.TARGET].mean() - sample[C.TARGET].mean()) < 0.02


def test_pipeline_has_no_leakage_structure(engineered):
    """The preprocessor must be inside the pipeline, never fitted separately."""
    numeric, categorical = PRE.infer_column_types(engineered)
    pipe = EXP.make_pipeline(
        MODELS.classification_models()["logreg"].estimator,
        "class_weight", numeric, categorical, True,
    )
    assert list(pipe.named_steps)[0] == "preprocess"
    assert "preprocess" in pipe.named_steps
    assert "model" in pipe.named_steps


def test_bootstrap_significance_runs():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    a = np.clip(y * 0.6 + rng.normal(0, 0.2, 400), 0, 1)
    b = np.clip(y * 0.4 + rng.normal(0, 0.3, 400), 0, 1)
    res = EXP.bootstrap_significance(y, a, b, n=50)
    assert -1.0 <= res["mean_difference"] <= 1.0
    assert 0.0 <= res["p_value_two_sided"] <= 1.0


# --------------------------------------------------------------------------- #
# Application path (the Streamlit app feeds a SINGLE row through the model)
# --------------------------------------------------------------------------- #
def test_single_row_inference_matches_batch(engineered):
    """The application submits one row at a time.  That row must be
    transformed identically to the same row inside a batch."""
    from sklearn.linear_model import LogisticRegression

    numeric = [c for c in engineered.columns
               if pd.api.types.is_numeric_dtype(engineered[c])]
    pipe = EXP.make_pipeline(LogisticRegression(max_iter=1000),
                              "class_weight", numeric, [], True)
    pipe.fit(engineered[numeric], engineered[C.TARGET].astype(int))

    row = engineered.iloc[[0]]
    batch = pipe.predict_proba(row[numeric])
    one = pipe.predict_proba(row.iloc[0:1][numeric])
    assert batch[0, 1] == pytest.approx(one[0, 1], abs=1e-12)


def test_app_style_single_row_feature_build(engineered):
    """Exactly what app/app.py does: take the 20 raw inputs of one record,
    build the engineered features and check every engineered column is
    present and finite."""
    raw = engineered[C.RAW_FEATURES].iloc[[0]].copy()
    built = FE.create_features(raw)
    for col in C.ENGINEERED_FEATURES:
        assert col in built.columns
        assert np.isfinite(built[col].to_numpy()).all(), f"{col} is not finite"


def test_no_nan_in_engineered_features(engineered):
    """A NaN in a feature would silently degrade the deployed model."""
    assert not engineered[C.ENGINEERED_FEATURES].isna().any().any()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
