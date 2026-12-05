"""
Explainable AI.

Three complementary explanation techniques are applied to the final model:

1. **SHAP** (TreeExplainer) - global attribution (beeswarm + mean |SHAP| bar)
   and local attribution (force-style waterfall) for individual predictions.
2. **Permutation importance** - model-agnostic ranking of feature influence.
3. **LIME** - local, surrogate-based explanations (used as a cross-check on
   the SHAP local explanations).

The linear model is additionally explained through its coefficients, which
gives an interpretable reference point against the black-box models.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# --------------------------------------------------------------------------- #
def _transformed(pipeline, X: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Apply the preprocessing block and return the matrix + feature names."""
    pre = pipeline.named_steps["preprocess"]
    Z = pre.transform(X)
    names = list(pre.get_feature_names_out())
    return Z, names


# --------------------------------------------------------------------------- #
# SHAP
# --------------------------------------------------------------------------- #
def shap_explain(
    pipeline,
    X: pd.DataFrame,
    n_background: int = 200,
    n_explain: int = 800,
    seed: int = C.SEED,
) -> dict:
    """Compute SHAP values for the estimator inside a fitted pipeline."""
    import shap

    model = pipeline.named_steps["model"]
    Z, names = _transformed(pipeline, X)
    rng = np.random.default_rng(seed)

    explainer = None
    kind = None
    if hasattr(model, "predict_proba"):
        try:
            explainer = shap.TreeExplainer(model)
            kind = "tree"
        except Exception:
            explainer = None
    if explainer is None:
        try:
            explainer = shap.KernelExplainer(
                lambda z: model.predict_proba(z)[:, 1],
                shap.kmeans(Z, min(n_background, len(Z))),
            )
            kind = "kernel"
        except Exception:
            explainer = shap.LinearExplainer(model, Z)
            kind = "linear"

    if kind == "kernel":
        sample_idx = rng.choice(len(Z), size=min(n_explain, len(Z)), replace=False)
        sv = explainer.shap_values(Z[sample_idx])
    else:
        sample_idx = rng.choice(len(Z), size=min(n_explain, len(Z)), replace=False)
        sv = explainer.shap_values(Z[sample_idx])
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]

    out = {"explainer": kind, "features": names,
           "shap_values_sample_idx": sample_idx.tolist()}

    try:
        np.save(C.REPORTS_DIR / "shap_values.npy", sv)
        np.save(C.REPORTS_DIR / "shap_background.npy", Z[sample_idx])
        with open(C.REPORTS_DIR / "shap_feature_names.json", "w", encoding="utf-8") as fh:
            json.dump(names, fh)
    except Exception:
        pass

    return {"explainer": kind, "features": names, "shap_values": sv,
            "explainer_obj": explainer, "Z": Z}


def plot_shap_beeswarm(result: dict, path: Path, title: str = "SHAP summary") -> None:
    """Beeswarm plot: every record's SHAP value for every feature.

    Drawn manually rather than through ``shap.summary_plot`` so that the
    behaviour is identical across SHAP versions and matplotlib releases.
    """
    sv = np.asarray(result["shap_values"])
    names = result["features"]
    disp_names = [n.split("__")[-1] if "__" in n else n for n in names]

    fig, ax = plt.subplots(figsize=(11, 6.4))
    try:
        order = np.argsort(np.abs(sv).mean(axis=0))
        rng = np.random.default_rng(0)
        vmax = float(np.abs(sv).max()) or 1.0
        for row, col in enumerate(order):
            vals = sv[:, col]
            jitter = rng.normal(0, 0.09, size=len(vals))
            sc = ax.scatter(vals, row + jitter, c=vals, cmap="coolwarm", s=5,
                            alpha=0.55, edgecolors="none", vmin=-vmax, vmax=vmax)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([disp_names[i] for i in order], fontsize=9)
        ax.axvline(0, color="black", linewidth=0.9)
        ax.set_xlabel("SHAP value  (impact on predicted high-flood-risk)")
        ax.set_title(title, fontsize=13, fontweight="bold")
        fig.colorbar(sc, ax=ax, label="Feature value (low -> high)", pad=0.01)
    except Exception as exc:  # pragma: no cover
        ax.text(0.5, 0.5, f"Could not draw beeswarm:\n{exc}", ha="center")
    fig.tight_layout()
    fig.savefig(path, dpi=C.FIGURE_DPI)
    plt.close(fig)


def plot_shap_bar(result: dict, path: Path, title: str = "Global SHAP importance") -> None:
    sv = np.asarray(result["shap_values"])
    names = result["features"]
    disp = [n.split("__")[-1] if "__" in n else n for n in names]
    imp = pd.DataFrame({"feature": disp, "mean_abs_shap": np.abs(sv).mean(axis=0)})
    imp = imp.sort_values("mean_abs_shap", ascending=True).tail(20)

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    ax.barh(imp["feature"], imp["mean_abs_shap"], color="#4C72B0",
            edgecolor="black", linewidth=0.4)
    ax.set_xlabel("mean |SHAP value|")
    ax.set_title(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=C.FIGURE_DPI)
    plt.close(fig)
    return imp


def plot_shap_local(result: dict, row_idx: int, path: Path,
                     title: str = "SHAP local explanation") -> pd.DataFrame:
    """Waterfall-style bar chart for one prediction."""
    sv = np.asarray(result["shap_values"])
    names = result["features"]
    disp = [n.split("__")[-1] if "__" in n else n for n in names]

    row = sv[row_idx]
    order = np.argsort(np.abs(row))[-12:]
    base = float(row.sum() - row[order].sum()) if len(row) else 0.0

    df = pd.DataFrame({"feature": [disp[i] for i in order], "shap": row[order]})
    df["abs"] = df["shap"].abs()
    df = df.sort_values("abs")

    fig, ax = plt.subplots(figsize=(9.5, 6))
    colors = ["#C44E52" if v > 0 else "#4C72B0" for v in df["shap"]]
    ax.barh(df["feature"], df["shap"], color=colors, edgecolor="black", linewidth=0.4)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_xlabel("SHAP contribution to the predicted risk score")
    ax.set_title(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=C.FIGURE_DPI)
    plt.close(fig)
    return df


# --------------------------------------------------------------------------- #
# Permutation importance
# --------------------------------------------------------------------------- #
def permutation_importance_table(
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 5,
    seed: int = C.SEED,
) -> pd.DataFrame:
    """Model-agnostic permutation importance on the *raw* feature space."""
    from sklearn.inspection import permutation_importance

    r = permutation_importance(
        pipeline, X, y, n_repeats=n_repeats, random_state=seed, n_jobs=-1,
        scoring="roc_auc",
    )
    return (
        pd.DataFrame({
            "feature": X.columns,
            "importance_mean": r.importances_mean,
            "importance_std": r.importances_std,
        })
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def plot_permutation_importance(df: pd.DataFrame, path: Path, title: str,
                                top: int = 20) -> None:
    plot_df = df.head(top).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    err = plot_df["importance_std"].fillna(0)
    ax.barh(plot_df["feature"], plot_df["importance_mean"], xerr=err,
            color="#55A868", edgecolor="black", linewidth=0.4, capsize=2)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_xlabel("Decrease in ROC-AUC when the feature is shuffled")
    ax.set_title(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=C.FIGURE_DPI)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Linear coefficients
# --------------------------------------------------------------------------- #
def linear_coefficients(pipeline, path: Path | None = None) -> pd.DataFrame:
    """Coefficient table of a linear model (interpretable reference)."""
    model = pipeline.named_steps["model"]
    pre = pipeline.named_steps["preprocess"]
    names = list(pre.get_feature_names_out())
    coef = np.asarray(model.coef_).ravel()
    df = pd.DataFrame({"feature": names, "coefficient": coef})
    df["abs"] = df["coefficient"].abs()
    df = df.sort_values("abs", ascending=False).reset_index(drop=True)
    if path is not None:
        df.to_csv(path, index=False)
    return df


def plot_linear_coefficients(df: pd.DataFrame, path: Path, title: str,
                             top: int = 20) -> None:
    plot_df = df.head(top).sort_values("coefficient")
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    colors = ["#C44E52" if v > 0 else "#4C72B0" for v in plot_df["coefficient"]]
    ax.barh(plot_df["feature"], plot_df["coefficient"], color=colors,
            edgecolor="black", linewidth=0.4)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_xlabel("Coefficient (log-odds)")
    ax.set_title(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=C.FIGURE_DPI)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# LIME
# --------------------------------------------------------------------------- #
def lime_explanation(pipeline, data: pd.DataFrame, num_features: int = 12):
    """Local surrogate explanation (returns None if `lime` is unavailable)."""
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except Exception:
        return None

    pre = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    names = [n.split("__")[-1] if "__" in n else n for n in pre.get_feature_names_out()]

    Z = np.asarray(pre.transform(data), dtype=float)
    if len(Z) < 10:
        rng = np.random.default_rng(C.SEED)
        Z_bg = Z[0:1] + rng.normal(0, 0.5, size=(200, Z.shape[1]))
    else:
        Z_bg = Z

    explainer = LimeTabularExplainer(
        Z_bg,
        feature_names=names,
        class_names=["low risk", "high risk"],
        mode="classification",
        discretize_continuous=True,
        random_state=C.SEED,
    )
    exp = explainer.explain_instance(
        Z[0],
        model.predict_proba,
        num_features=num_features,
    )
    return exp


def plot_lime(explanation, path: Path, title: str = "LIME local explanation") -> None:
    if explanation is None:
        return
    pairs = explanation.as_list()
    labels = [p[0] for p in reversed(pairs)]
    values = [p[1] for p in reversed(pairs)]
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    colors = ["#C44E52" if v > 0 else "#4C72B0" for v in values]
    ax.barh(labels, values, color=colors, edgecolor="black", linewidth=0.4)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_xlabel("Influence on local high-flood-risk probability")
    ax.set_title(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=C.FIGURE_DPI)
    plt.close(fig)
