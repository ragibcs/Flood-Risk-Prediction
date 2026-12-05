"""
Exploratory Data Analysis.

Produces every figure and the accompanying numerical summary that appear in
Section 6 of the report.  All figures are written to ``artifacts/figures``.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import features as FE

warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": C.FIGURE_DPI,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfbfd",
    }
)

SUMMARY: dict = {}


def _save(fig, name: str) -> Path:
    path = C.FIGURES_DIR / f"{name}.{C.FIGURE_FORMAT}"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"    [figure] {path.name}")
    return path


# --------------------------------------------------------------------------- #
def dataset_overview(df: pd.DataFrame) -> None:
    """Shape, dtypes, head/tail snapshot."""
    SUMMARY["shape"] = list(df.shape)
    SUMMARY["n_features_raw"] = len(C.RAW_FEATURES)
    SUMMARY["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}
    SUMMARY["memory_mb"] = round(df.memory_usage(deep=True).sum() / 1e6, 2)
    SUMMARY["head"] = df.head(3).to_dict(orient="records")
    SUMMARY["missing_total"] = int(df.isna().sum().sum())
    SUMMARY["missing_per_column"] = df.isna().sum().to_dict()
    SUMMARY["duplicate_rows"] = int(df.duplicated().sum())
    SUMMARY["duplicate_feature_vectors"] = int(
        df[C.RAW_FEATURES].duplicated().sum()
    )
    SUMMARY["duplicate_ids"] = int(df["id"].duplicated().sum())


def target_analysis(df: pd.DataFrame) -> None:
    """Target distribution, class balance and the binarisation threshold."""
    t = df[C.TARGET_REGRESSION]
    SUMMARY["target_describe"] = t.describe().to_dict()
    SUMMARY["target_skew"] = float(t.skew())
    SUMMARY["target_kurtosis"] = float(t.kurtosis())

    counts = df[C.TARGET].value_counts().sort_index()
    SUMMARY["class_counts"] = {str(int(k)): int(v) for k, v in counts.items()}
    SUMMARY["positive_rate"] = float(df[C.TARGET].mean())
    SUMMARY["imbalance_ratio"] = float(
        counts.max() / max(counts.min(), 1)
    )
    SUMMARY["risk_threshold"] = C.RISK_THRESHOLD

    # threshold sweep -------------------------------------------------- #
    sweep = []
    for thr in [0.50, 0.52, 0.54, 0.55, 0.56, 0.58, 0.60]:
        pos = float((t >= thr).mean())
        sweep.append({"threshold": thr, "positive_rate": pos,
                      "imbalance_ratio": (1 - pos) / pos if pos else float("inf")})
    SUMMARY["threshold_sweep"] = sweep

    # ---- figure: target histogram ------------------------------------- #
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.hist(t, bins=80, color="#4C72B0", edgecolor="white", linewidth=0.3)
    ax.axvline(C.RISK_THRESHOLD, color="#C44E52", linestyle="--", linewidth=2,
               label=f"High-risk threshold = {C.RISK_THRESHOLD}")
    ax.axvline(t.mean(), color="#55A868", linestyle=":", linewidth=2,
               label=f"Mean = {t.mean():.4f}")
    ax.set_xlabel("Flood Probability")
    ax.set_ylabel("Number of records")
    ax.set_title("Distribution of the target variable (Flood Probability)",
                 fontsize=13, fontweight="bold")
    ax.legend()
    _save(fig, "eda_01_target_distribution")

    # ---- figure: class balance --------------------------------------- #
    fig, ax = plt.subplots(figsize=(7, 4.4))
    labels = ["No high-risk flood", "High-risk flood"]
    vals = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    bars = ax.bar(labels, vals, color=["#8FA9C4", "#C44E52"], edgecolor="black",
                  linewidth=0.6)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.01,
                f"{v:,}\n({v / sum(vals):.2%})", ha="center", fontsize=10)
    ax.set_ylabel("Number of records")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_title("Class distribution of the derived high-flood-risk target",
                 fontsize=13, fontweight="bold")
    _save(fig, "eda_02_class_distribution")

    # ---- figure: threshold sweep ------------------------------------- #
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = [s["threshold"] for s in sweep]
    y = [s["positive_rate"] for s in sweep]
    ax.plot(x, y, "o-", color="#4C72B0", linewidth=2)
    ax.axvline(C.RISK_THRESHOLD, color="#C44E52", linestyle="--", linewidth=1.8)
    ax.set_xlabel("Flood-probability threshold")
    ax.set_ylabel("Share of records flagged as high risk")
    ax.set_title("Choosing the high-risk threshold", fontsize=13, fontweight="bold")
    for xi, yi in zip(x, y):
        ax.annotate(f"{yi:.1%}", (xi, yi), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=8)
    _save(fig, "eda_03_threshold_sweep")


def missing_and_duplicates(df: pd.DataFrame) -> None:
    """Missing-value and duplicate diagnostics."""
    missing = df.isna().sum()
    fig, ax = plt.subplots(figsize=(9, 4.0))
    if missing.sum() == 0:
        ax.bar(["All columns"], [1], color="#55A868")
        ax.text(0, 1.02, "No missing values in any column", ha="center",
                fontweight="bold")
        ax.set_ylabel("Missing cells")
        ax.set_ylim(0, 1.2)
    else:
        ax.bar(missing.index, missing.values, color="#C44E52")
        ax.set_ylabel("Missing cells")
        ax.tick_params(axis="x", rotation=70)
    ax.set_title("Missing-value analysis", fontsize=13, fontweight="bold")
    _save(fig, "eda_04_missing_values")


def feature_distributions(df: pd.DataFrame) -> None:
    """Grid of histograms for the 20 raw indicators."""
    ncols = 5
    nrows = int(np.ceil(len(C.RAW_FEATURES) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 3.1 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, C.RAW_FEATURES):
        ax.hist(df[col], bins=25, color="#4C72B0", edgecolor="white", linewidth=0.3)
        ax.set_title(col, fontsize=9.5)
        ax.tick_params(labelsize=8)
    for ax in axes[len(C.RAW_FEATURES):]:
        ax.axis("off")
    fig.suptitle("Distributions of the 20 published risk indicators",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, "eda_05_feature_distributions")


def outlier_analysis(df: pd.DataFrame) -> None:
    """Box-plots + IQR outlier counts."""
    ncols = 5
    nrows = int(np.ceil(len(C.RAW_FEATURES) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 2.9 * nrows))
    axes = np.atleast_1d(axes).ravel()
    outlier_counts = {}
    for ax, col in zip(axes, C.RAW_FEATURES):
        s = df[col]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier_counts[col] = int(((s < lo) | (s > hi)).sum())
        ax.boxplot(s, vert=True, patch_artist=True,
                   boxprops=dict(facecolor="#A9C4E4", edgecolor="#2F4B7C"),
                   medianprops=dict(color="#C44E52", linewidth=1.8),
                   flierprops=dict(marker="o", markersize=2.5, alpha=0.45,
                                   markerfacecolor="#C44E52", markeredgecolor="none"))
        ax.set_title(f"{col}  (n_out={outlier_counts[col]})", fontsize=9)
        ax.tick_params(labelsize=8)
    for ax in axes[len(C.RAW_FEATURES):]:
        ax.axis("off")
    fig.suptitle("Outlier analysis (box-plots, Tukey 1.5 x IQR rule)",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, "eda_06_outliers_boxplot")

    SUMMARY["outlier_counts_iqr"] = outlier_counts
    SUMMARY["outlier_total"] = int(sum(outlier_counts.values()))


def correlation_analysis(df: pd.DataFrame) -> None:
    """Correlation heat-map and target-correlation ranking."""
    corr = df[C.RAW_FEATURES + [C.TARGET_REGRESSION]].corr()

    fig, ax = plt.subplots(figsize=(12.5, 10.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(corr.index, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            if i == j:
                continue
            val = corr.iloc[i, j]
            if abs(val) > 0.35:
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.2,
                        color="white" if abs(val) > 0.6 else "black")
    fig.colorbar(im, ax=ax, shrink=0.75, label="Pearson correlation")
    ax.set_title("Feature correlation heat-map", fontsize=13, fontweight="bold")
    ax.grid(False)
    fig.tight_layout()
    _save(fig, "eda_07_correlation_heatmap")

    with_target = (
        df[C.RAW_FEATURES + [C.TARGET_REGRESSION]]
        .corr()[C.TARGET_REGRESSION]
        .drop(C.TARGET_REGRESSION)
        .sort_values(key=abs, ascending=False)
    )
    SUMMARY["correlation_with_target"] = with_target.round(4).to_dict()

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    vals = with_target.values
    colors = ["#C44E52" if v > 0 else "#4C72B0" for v in vals]
    ax.barh(with_target.index[::-1], vals[::-1], color=colors[::-1],
            edgecolor="black", linewidth=0.4)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_xlabel("Pearson correlation with Flood Probability")
    ax.set_title("Feature-to-target correlation", fontsize=13, fontweight="bold")
    _save(fig, "eda_08_target_correlation")


def relationship_plots(df: pd.DataFrame) -> None:
    """Scatter + pair plots for the strongest relationships."""
    top = list(SUMMARY["correlation_with_target"].keys())[:4]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, col in zip(axes.ravel(), top):
        ax.scatter(df[col], df[C.TARGET_REGRESSION], s=4, alpha=0.08,
                   color="#4C72B0", edgecolors="none")
        ax.set_xlabel(col)
        ax.set_ylabel("Flood Probability")
        ax.set_title(f"r = {SUMMARY['correlation_with_target'][col]:.3f}",
                     fontsize=10.5)
    fig.suptitle("Relationship between the strongest predictors and the target",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, "eda_09_relationship_scatter")

    # pairwise plot on a manageable sample
    import seaborn as sns

    sample = df.sample(n=8_000, random_state=C.SEED)
    pair_cols = top + [C.TARGET_REGRESSION]
    g = sns.pairplot(sample[pair_cols], diag_kind="kde", plot_kws={"s": 8,
                                                                  "alpha": 0.35},
                     corner=True,
                     diag_kws={"color": "#C44E52", "linewidth": 0})
    g.figure.suptitle("Pair plot of the strongest predictors", fontsize=13,
                      fontweight="bold")
    g.figure.tight_layout(rect=[0, 0, 1, 0.97])
    _save(g.figure, "eda_10_pair_plot")


def principal_component_view(df: pd.DataFrame) -> None:
    """PCA projection coloured by the binary target."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    sample = df.sample(n=40_000, random_state=C.SEED)
    X = StandardScaler().fit_transform(sample[C.RAW_FEATURES].values)
    pca = PCA(n_components=2, random_state=C.SEED)
    Z = pca.fit_transform(X)
    explained = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(9, 6.4))
    for label, colour, name in ((0, "#8FA9C4", "No high-risk flood"),
                                (1, "#C44E52", "High-risk flood")):
        m = sample[C.TARGET].values == label
        ax.scatter(Z[m, 0], Z[m, 1], s=5, alpha=0.35, c=colour,
                   edgecolors="none", label=name)
    ax.set_xlabel(f"PC1 ({explained[0]:.1%} of variance)")
    ax.set_ylabel(f"PC2 ({explained[1]:.1%} of variance)")
    ax.set_title("PCA projection of the raw feature space", fontsize=13,
                 fontweight="bold")
    ax.legend()
    _save(fig, "eda_11_pca_projection")
    SUMMARY["pca_explained_variance"] = [float(v) for v in explained]


def drift_check(df: pd.DataFrame) -> None:
    """Is the dataset homogeneous with respect to the record index?"""
    tmp = df.copy()
    tmp["decile"] = pd.qcut(tmp["id"], 10, labels=False)
    g = tmp.groupby("decile")[C.TARGET_REGRESSION].agg(["mean", "std", "count"])
    SUMMARY["drift_by_decile"] = {
        str(int(k)): {"mean": float(v["mean"]), "std": float(v["std"])}
        for k, v in g.iterrows()
    }
    corr = float(np.corrcoef(tmp["id"], tmp[C.TARGET_REGRESSION])[0, 1])
    SUMMARY["corr_id_target"] = corr

    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.plot(g.index, g["mean"], "o-", color="#4C72B0", linewidth=2)
    ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"],
                    alpha=0.2, color="#4C72B0")
    ax.set_xlabel("Record-index decile (chronological order of the file)")
    ax.set_ylabel("Mean Flood Probability")
    ax.set_title(
        f"Dataset homogeneity check  (corr(id, target) = {corr:+.5f})",
        fontsize=13, fontweight="bold",
    )
    _save(fig, "eda_12_drift_check")


def engineered_feature_check(df: pd.DataFrame) -> None:
    """Sanity-check the engineered features against the target."""
    eng = FE.create_features(df)
    corr = (
        eng[C.ENGINEERED_FEATURES + [C.TARGET_REGRESSION]]
        .corr()[C.TARGET_REGRESSION]
        .drop(C.TARGET_REGRESSION)
    )
    SUMMARY["engineered_correlations"] = corr.round(4).to_dict()

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    vals = corr.values
    colors = ["#C44E52" if v > 0 else "#4C72B0" for v in vals]
    ax.barh(corr.index[::-1], vals[::-1], color=colors[::-1], edgecolor="black",
            linewidth=0.4)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_xlabel("Pearson correlation with Flood Probability")
    ax.set_title("Do the engineered features carry signal?", fontsize=13,
                 fontweight="bold")
    _save(fig, "eda_13_engineered_features")


# --------------------------------------------------------------------------- #
def run_eda(df: pd.DataFrame | None = None) -> dict:
    """Execute the full EDA suite and return the summary dictionary."""
    if df is None:
        from .data_loader import load_canonical

        df = load_canonical()

    print("[EDA] dataset overview")
    dataset_overview(df)
    print("[EDA] target analysis")
    target_analysis(df)
    print("[EDA] missing values & duplicates")
    missing_and_duplicates(df)
    print("[EDA] feature distributions")
    feature_distributions(df)
    print("[EDA] outliers")
    outlier_analysis(df)
    print("[EDA] correlations")
    correlation_analysis(df)
    print("[EDA] relationships")
    relationship_plots(df)
    print("[EDA] PCA view")
    principal_component_view(df)
    print("[EDA] drift check")
    drift_check(df)
    print("[EDA] engineered features")
    engineered_feature_check(df)

    out = C.REPORTS_DIR / "eda_summary.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(SUMMARY, fh, indent=2, default=str)
    print(f"[EDA] summary written to {out}")
    return SUMMARY
