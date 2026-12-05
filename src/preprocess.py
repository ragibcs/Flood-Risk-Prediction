"""
Preprocessing utilities.

Everything in this module is designed to be embedded in a scikit-learn
`Pipeline` so that imputation / encoding / scaling are re-fitted **only** on
the training fold.  This eliminates the single most common source of data
leakage in student projects.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C


# --------------------------------------------------------------------------- #
# Column typing
# --------------------------------------------------------------------------- #
def infer_column_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split the feature frame into (numeric, categorical) column lists."""
    numeric, categorical = [], []
    for col in df.columns:
        if col in {"id", C.TARGET, C.TARGET_REGRESSION}:
            continue
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            numeric.append(col)
        elif s.dtype == "string" or s.dtype == object:
            categorical.append(col)
    return numeric, categorical


# --------------------------------------------------------------------------- #
# Preprocessor
# --------------------------------------------------------------------------- #
def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale: bool = True,
    drop: list[str] | None = None,
) -> ColumnTransformer:
    """Build a `ColumnTransformer` with imputation, encoding and scaling.

    Parameters
    ----------
    numeric_cols:
        Continuous columns.
    categorical_cols:
        Discrete columns (one-hot encoded, `handle_unknown="ignore"` so the
        pipeline can still transform unseen categories at inference time).
    scale:
        Whether to standardise numeric columns.  Turn this off for tree-based
        learners, which are scale invariant, and on for distance/kernel/linear
        learners, which are not.
    drop:
        Optional columns to drop before transforming (e.g. raw identifiers).
    """
    numeric_cols = [c for c in numeric_cols if c not in (drop or [])]
    categorical_cols = [c for c in categorical_cols if c not in (drop or [])]

    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
    ]

    blocks = []
    if numeric_cols:
        blocks.append(("num", Pipeline(num_steps), numeric_cols))
    if categorical_cols:
        blocks.append(("cat", Pipeline(cat_steps), categorical_cols))

    if not blocks:
        raise ValueError("No usable feature columns were supplied.")

    return ColumnTransformer(blocks, remainder="drop", verbose_feature_names_out=False)


def make_pipeline(
    estimator,
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale: bool = True,
    drop: list[str] | None = None,
) -> Pipeline:
    """Full pipeline: preprocessing -> estimator."""
    pre = build_preprocessor(numeric_cols, categorical_cols, scale=scale, drop=drop)
    return Pipeline([("preprocess", pre), ("model", estimator)])


# --------------------------------------------------------------------------- #
# Outlier handling
# --------------------------------------------------------------------------- #
def winsorize(
    df: pd.DataFrame,
    columns: list[str],
    lower: float = 0.005,
    upper: float = 0.995,
) -> pd.DataFrame:
    """Clip extreme values at symmetric percentiles.

    Winsorisation is preferred over outright deletion because the dataset
    contains physically meaningful extremes (e.g. extreme monsoon rainfall);
    removing them would discard genuine flood events.
    """
    df = df.copy()
    for col in columns:
        if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        lo = df[col].quantile(lower)
        hi = df[col].quantile(upper)
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            df[col] = df[col].clip(lower=lo, upper=hi)
    return df


def remove_duplicates(df: pd.DataFrame, subset: list[str] | None = None) -> pd.DataFrame:
    """Drop exact duplicate records."""
    before = len(df)
    df = df.drop_duplicates(subset=subset).reset_index(drop=True)
    df.attrs["duplicates_removed"] = before - len(df)
    return df
