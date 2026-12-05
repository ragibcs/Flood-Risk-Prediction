"""
Feature engineering.

Two complementary families of transformation are applied:

1. **Domain-based feature creation** — new columns derived from the physical
   meaning of the existing ones (e.g. *rainfall × river level* interaction,
   seasonal rainfall anomaly, green-cover ratio, governance deficit).  These
   are interpretable by construction, which matters for a disaster-management
   use case where an official needs to justify every alert.

2. **Feature selection** — correlation screening, Recursive Feature
   Elimination (RFE) and permutation importance are used to prune the feature
   space before the final model is fitted.

All functions are pure, deterministic and unit-tested in `tests/`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

#: Upper bound of the published 0-20 indicator score scale.  Quality
#: indicators ("higher is better") are converted into a *shortfall* against
#: this value, which is what makes the deficit features non-negative.
INDICATOR_MAX = 20


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _has(df: pd.DataFrame, cols: list[str]) -> bool:
    return all(c in df.columns for c in cols)


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.replace(0, np.nan)


# --------------------------------------------------------------------------- #
# Domain-based feature creation
# --------------------------------------------------------------------------- #
def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with engineered domain features appended.

    The function is schema-aware: it adds the interaction features that are
    meaningful for whichever variant of the dataset is present.
    """
    df = df.copy()

    # ------------------------------------------------------------------ #
    # Binary variant: physical / hydrological features
    # ------------------------------------------------------------------ #
    if _has(df, ["Rainfall", "River Level", "Water Level"]):
        # Rainfall falling on an already-full river is the classic compound
        # driver of catastrophic flooding.
        df["Rainfall_x_RiverLevel"] = df["Rainfall"] * df["River Level"]
        # Difference between the two water gauges: a small gap means the
        # catchment is already saturated.
        df["WaterLevel_Gap"] = df["Water Level"] - df["River Level"]
        # Simple, physically transparent risk index.
        df["Flood_Index"] = (
            df["Rainfall"] / df["Rainfall"].quantile(0.99)
            + df["Water Level"] / df["Water Level"].quantile(0.99)
            + df["River Level"] / df["River Level"].quantile(0.99)
        ) / 3.0

    if _has(df, ["Forest Area", "Cropland Area"]):
        # Share of the catchment that still absorbs water.
        df["Green_Cover_Ratio"] = _safe_div(
            df["Forest Area"], df["Forest Area"] + df["Cropland Area"]
        )

    if _has(df, ["Urbanization", "Deforestation"]):
        # Hardening of the catchment surface amplifies run-off.
        df["Urban_Deforestation_Interaction"] = df["Urbanization"] * df["Deforestation"]

    if _has(df, ["Population Density", "Urbanization"]):
        # People and impermeable surface exposed to a single event.
        df["Exposure_Index"] = df["Population Density"] * (1 + df["Urbanization"]) / 1000.0

    if _has(df, ["Rainfall", "Month"]):
        # Seasonal anomaly: how unusual is this month's rainfall compared with
        # the typical rainfall for that calendar month?
        month_median = df.groupby("Month")["Rainfall"].transform("median")
        df["Rainfall_Seasonal_Anomaly"] = df["Rainfall"] - month_median
        df["Rainfall_Seasonal_Ratio"] = _safe_div(df["Rainfall"], month_median)

    if _has(df, ["Month"]):
        # Cyclical encoding of the monsoon calendar (avoids the artificial
        # ordering December(12) -> January(1)).
        month = pd.to_numeric(df["Month"], errors="coerce")
        df["Month_sin"] = np.sin(2 * np.pi * (month - 1) / 12.0)
        df["Month_cos"] = np.cos(2 * np.pi * (month - 1) / 12.0)

    if _has(df, ["Rainfall", "Population Density"]):
        # Water available per person - a water-supply stress indicator.
        df["Water_Per_Capita"] = df["Rainfall"] / (1 + df["Population Density"])

    # ------------------------------------------------------------------ #
    # Regression variant: socio-environmental deficit features
    # ------------------------------------------------------------------ #
    if _has(df, ["DamsQuality", "DrainageSystems"]):
        # Every indicator is scored 0-20 where *higher is better* for the
        # quality indicators, so the deficit is the shortfall from a perfect
        # score of 20.
        df["Infrastructure_Deficit"] = (
            (INDICATOR_MAX - df["DamsQuality"]) + (INDICATOR_MAX - df["DrainageSystems"])
        ) / 2.0

    if _has(df, ["IneffectiveDisasterPreparedness", "InadequatePlanning"]):
        df["Governance_Deficit"] = (
            (INDICATOR_MAX - df["IneffectiveDisasterPreparedness"])
            + (INDICATOR_MAX - df["InadequatePlanning"])
        ) / 2.0

    if _has(df, ["MonsoonIntensity", "ClimateChange", "Deforestation"]):
        df["Environmental_Stress"] = (
            df["MonsoonIntensity"] + df["ClimateChange"] + df["Deforestation"]
        ) / 3.0

    if _has(df, ["Urbanization", "PopulationScore", "Encroachments", "WetlandLoss"]):
        df["Urban_Pressure"] = (
            df["Urbanization"] + df["PopulationScore"] + df["Encroachments"] + df["WetlandLoss"]
        ) / 4.0

    factor_cols = [
        c for c in df.columns
        if c in {
            "MonsoonIntensity", "TopographyDrainage", "RiverManagement", "Deforestation",
            "Urbanization", "ClimateChange", "DamsQuality", "Siltation",
            "AgriculturalPractices", "Encroachments", "IneffectiveDisasterPreparedness",
            "DrainageSystems", "CoastalVulnerability", "Landslides", "Watersheds",
            "DeterioratingInfrastructure", "PopulationScore", "WetlandLoss",
            "InadequatePlanning", "PoliticalFactors",
        }
    ]
    if factor_cols:
        # Transparent "expert score" prior over all twenty risk factors.
        df["Expert_Risk_Score"] = df[factor_cols].mean(axis=1)
        # How much the engineered features actually depart from the naive mean.
        df["Risk_Spread"] = df[factor_cols].std(axis=1)

    if _has(df, ["Infrastructure_Deficit", "Governance_Deficit"]):
        # Poor infrastructure *and* poor governance compound each other: an
        # unrepaired dam in a district without a functioning evacuation plan
        # is far more dangerous than either factor alone.
        df["Infrastructure_Governance_Interaction"] = (
            df["Infrastructure_Deficit"] * df["Governance_Deficit"]
        )

    if _has(df, ["Expert_Risk_Score", "Environmental_Stress", "Urban_Pressure"]):
        # How much the *controllable* factors raise the overall risk level.
        df["Catchment_Resilience"] = (
            df["Expert_Risk_Score"] + df["Environmental_Stress"] + df["Urban_Pressure"]
        ) / 3.0

    return df


# --------------------------------------------------------------------------- #
# Feature selection
# --------------------------------------------------------------------------- #
def correlation_screen(
    df: pd.DataFrame,
    target: str = C.TARGET,
    threshold: float = 0.05,
    exclude: list[str] | None = None,
) -> list[str]:
    """Keep features whose absolute Pearson correlation with the target is
    above `threshold`."""
    exclude = set(exclude or []) | {C.TARGET_REGRESSION, "id"}
    numeric = df.select_dtypes(include=[np.number])
    numeric = numeric[[c for c in numeric.columns if c not in exclude]]
    if numeric.empty or target not in numeric.columns:
        return []
    corr = numeric.corr(numeric_only=True)[target].dropna()
    keep = corr[abs(corr) >= threshold].index.tolist()
    # Always keep at least the 10 strongest features.
    if len(keep) < 10:
        keep = corr.abs().nlargest(min(10, len(corr))).index.tolist()
    return keep


def rfe_select(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    n_features: int = 12,
    step: int = 2,
    cv: int = 3,
    random_state: int = C.SEED,
) -> list[str]:
    """Recursive Feature Elimination with cross-validated ranking."""
    from sklearn.feature_selection import RFE, RFECV

    try:
        rfecv = RFECV(
            estimator=estimator,
            step=step,
            cv=cv,
            scoring="roc_auc",
            min_features_to_select=max(3, min(6, X.shape[1])),
            n_jobs=-1,
            random_state=random_state,
        )
        rfecv.fit(X, y)
        return X.columns[rfecv.support_].tolist()
    except Exception:
        rfe = RFE(estimator=estimator, n_features_to_select=min(n_features, X.shape[1]), step=step)
        rfe.fit(X, y)
        return X.columns[rfe.support_].tolist()


def permutation_importance_table(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 5,
    random_state: int = C.SEED,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Permutation importance computed on the *engineered* feature space."""
    from sklearn.inspection import permutation_importance

    r = permutation_importance(
        estimator, X, y, n_repeats=n_repeats, random_state=random_state, n_jobs=n_jobs
    )
    return (
        pd.DataFrame(
            {
                "feature": X.columns,
                "importance_mean": r.importances_mean,
                "importance_std": r.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
