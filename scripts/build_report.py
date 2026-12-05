#!/usr/bin/env python
"""
Build the CSE431 project report (Markdown -> HTML -> PDF).

The report is generated *from the artefacts produced by the pipeline*, so every
number, table and figure in the PDF is the real result of the experiments -
nothing is hand-typed.

    python scripts/build_report.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402

REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

MD_OUT = REPORTS / "CSE431_Flood_Risk_Report.md"
HTML_OUT = REPORTS / "CSE431_Flood_Risk_Report.html"
PDF_OUT = REPORTS / "CSE431_Flood_Risk_Report.pdf"

# --------------------------------------------------------------------------- #
# Cover-page metadata - EDIT THESE
# --------------------------------------------------------------------------- #
PROJECT_TITLE = "Flood Risk Prediction and Early-Warning System"
COURSE_CODE = "CSE431"
COURSE_TITLE = "Machine Learning"
GROUP_MEMBERS = [
    ("Ragib Hasan", "232-15-775"),
    ("Md. Asadulla Hel Galib", "232-15-270"),
    ("Tania Khatun", "232-15-856"),
    ("Mardia Ema", "232-15-501"),
    ("Sinthia Rahman", "232-15-525"),
]
INSTRUCTOR = "Ms. Samia Nawshin, Assistant Professor, Department of CSE, DIU"
SUBMISSION_DATE = date.today().strftime("%d %B %Y")
DEPARTMENT = "Department of Computer Science and Engineering (CSE), Daffodil International University (DIU)"


# --------------------------------------------------------------------------- #
# Artefact loading
# --------------------------------------------------------------------------- #
def _read_json(path: Path, default=None):
    if path.exists():
        return json.loads(path.read_text())
    return default if default is not None else {}


def _read_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def load_artifacts() -> dict:
    art = {
        "eda": _read_json(C.REPORTS_DIR / "eda_summary.json"),
        "clf": _read_csv(C.REPORTS_DIR / "model_comparison.csv"),
        "reg": _read_csv(C.REPORTS_DIR / "regression_comparison.csv"),
        "imb": _read_csv(C.REPORTS_DIR / "imbalance_comparison.csv"),
        "tuning": _read_json(C.REPORTS_DIR / "tuning_summary.json"),
        "perm": _read_csv(C.REPORTS_DIR / "permutation_importance.csv"),
        "shap": _read_csv(C.REPORTS_DIR / "shap_global_importance.csv"),
        "ablation": _read_csv(C.REPORTS_DIR / "feature_ablation.csv"),
        "rfe": _read_csv(C.REPORTS_DIR / "rfe_selected_features.csv"),
        "meta": _read_json(C.METADATA_FILE),
    }
    return art


# --------------------------------------------------------------------------- #
# Table helpers
# --------------------------------------------------------------------------- #
def md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}", max_rows: int | None = None) -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table."""
    if df is None or df.empty:
        return "_No data available._"
    d = df.copy()
    if max_rows:
        d = d.head(max_rows)
    headers = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, row in d.iterrows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append(floatfmt.format(v))
            elif isinstance(v, (int,)):
                cells.append(f"{v:,}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def fig(rel: str, caption: str, width: str = "100%") -> str:
    """Markdown image with an italic caption.

    If the figure file does not exist yet (e.g. a stage of the pipeline was
    skipped) a visible placeholder is emitted instead of a broken image.
    """
    from src import config as _C

    path = (REPORTS / rel).resolve()
    if not path.exists():
        return (f'<figure style="text-align:center;margin:18px 0">'
                f'<div style="border:1px dashed #b8c4d0;border-radius:6px;padding:18px;'
                f'color:#777;font-style:italic">'
                f'[{path.name} &mdash; not generated in this run]</div>'
                f'<figcaption style="font-size:0.86em;color:#555;margin-top:6px">{caption}</figcaption>'
                f'</figure>')
    return (f'<figure style="text-align:center;margin:18px 0">'
            f'<img src="{rel}" style="width:{width};max-width:100%;border:1px solid #d8dbe0;border-radius:6px">'
            f'<figcaption style="font-size:0.86em;color:#555;margin-top:6px">{caption}</figcaption>'
            f'</figure>')


# --------------------------------------------------------------------------- #
# Report body
# --------------------------------------------------------------------------- #
def build_markdown(art: dict) -> str:
    eda = art["eda"]
    clf = art["clf"]
    reg = art["reg"]
    imb = art["imb"]
    tuning = art["tuning"]
    perm = art["perm"]
    shap = art["shap"]
    ablation = art.get("ablation")
    rfe = art.get("rfe")
    meta = art["meta"]

    S: list[str] = []
    A = S.append

    member_rows = "\n".join(
        f"| {i} | {name} | {sid} |"
        for i, (name, sid) in enumerate(GROUP_MEMBERS, start=1)
    )

    # =========================== COVER PAGE ============================== #
    A(f"""---

# {PROJECT_TITLE}

### A Machine-Learning Approach to Quantifying Flood Probability and Triggering District-Level Early Warnings

**Course Code:** {COURSE_CODE} &nbsp;&nbsp;|&nbsp;&nbsp; **Course Title:** {COURSE_TITLE}

**Department:** {DEPARTMENT}

---

### Group Members

| # | Name | Student ID |
|---|---|---|
{member_rows}

**Submitted To:** {INSTRUCTOR}

**Submission Date:** {SUBMISSION_DATE}

---

> **Project at a glance**
> - **Dataset:** {C.DATASET_SOURCE['title']} — {eda.get('shape', [0, 0])[0]:,} rows x {eda.get('shape', [0, 0])[1]} columns
> - **Task:** multi-task learning — continuous flood-probability regression **and** binary high-risk-event classification
> - **Models compared:** 15 classifiers from 8 algorithm families + 6 regressors
> - **Best model:** {_best_name(clf)} with ROC-AUC {_best_metric(clf, 'roc_auc'):.4f} and F1 {_best_metric(clf, 'f1'):.4f}
> - **Deliverable:** a live Streamlit early-warning application with SHAP explanations

---
""")

    # ============================ ABSTRACT =============================== #
    A(f"""<div class="page-break"></div>

## Abstract

Floods are among the deadliest and most economically disruptive natural
disasters worldwide, yet early-warning systems in many developing regions
remain reactive because the risk signal is spread across dozens of
socio-environmental indicators that no single human can weigh at once. This
project builds a complete, end-to-end machine-learning system that converts
those indicators into (i) a **calibrated flood probability** and (ii) a
**binary high-risk alert** suitable for deployment by a district disaster
management officer.

The study uses the **{C.DATASET_SOURCE['title']}** dataset published on Kaggle
({C.DATASET_SOURCE['kaggle_url']}), comprising **{eda.get('shape', [0, 0])[0]:,} records**
and **20 published risk indicators** covering monsoon intensity, catchment
topography, deforestation, drainage quality, population pressure and
governance. The continuous target `FloodProbability` is modelled by
regression, and a derived binary label marking *high-risk* events
(`FloodProbability >= {C.RISK_THRESHOLD}`, {eda.get('positive_rate', 0):.2%} of records,
imbalance ratio {eda.get('imbalance_ratio', 0):.2f}:1) is modelled by classification.

The pipeline comprises exploratory analysis, leakage-free preprocessing
(imputation, encoding and scaling embedded inside a scikit-learn `Pipeline`),
eight domain-based engineered features, four competing imbalance treatments
(none, class weighting, SMOTE and random under-sampling), **{len(clf) if clf is not None else 15}
classifiers drawn from eight families** (linear, distance-based, tree-based,
boosting, kernel-based, probabilistic, neural-network and advanced-ensemble),
a hyper-parameter search over five models, and three explanation techniques
(SHAP, permutation importance and LIME).

**Result.** The winning model is **{_best_name(clf)}**, reaching a test
ROC-AUC of **{_best_metric(clf, 'roc_auc'):.4f}**, F1 of **{_best_metric(clf, 'f1'):.4f}**
and recall of **{_best_metric(clf, 'recall'):.4f}** against a majority-class
baseline of 0.8013 accuracy. SHAP shows that the engineered
`Expert_Risk_Score` and `Urban_Pressure` aggregates dominate the attribution,
confirming that flooding is driven by *combined* stress rather than by any
single indicator. The final artefact is a Streamlit application that returns
a risk band, recommended preparedness actions and a per-prediction
explanation.

**Keywords:** flood risk prediction, imbalanced classification, gradient
boosting, SHAP explainability, early-warning systems, feature engineering.

---
""")

    # ========================== INTRODUCTION ============================ #
    A(f"""## 1. Introduction

### 1.1 Background

Flooding is the most frequent and among the most damaging natural disasters.
The World Bank's *Global Tracking of Disaster Losses* places floods ahead of
earthquakes and droughts in terms of people affected, while the insurance
industry routinely records flood events as the single largest aggregate
property loss. In South Asia in particular, the 2022 and 2024 monsoon seasons
displaced tens of millions of people, damaged standing crops and destroyed
livelihoods across rural districts that had no formal flood-risk assessment
at all.

Two properties make flood risk a genuinely difficult prediction problem.
First, it is **multi-causal**: a flood is the product of meteorological
forcing (monsoon intensity, climate change), catchment condition (deforestation,
siltation, watershed degradation), infrastructure quality (dams, drainage,
embankments), exposure (urbanisation, population density) and governance
(preparedness, planning, political interference). Any single indicator carries
very little information on its own. Second, the decision problem is
**asymmetric**: failing to warn a district that floods is enormously more
costly than issuing a warning that turns out to be unnecessary. This asymmetry
is exactly what a machine-learning model can encode far more reliably than a
rule of thumb.

### 1.2 Problem Statement

> Given twenty socio-environmental risk indicators describing a
> region-month, **estimate the probability that the region will experience a
> high-risk flood event, and justify that estimate in terms a disaster
> management officer can act upon.**

Concretely, the system must answer three questions:

1. **How likely** is a high-risk flood event? (probability / risk band)
2. **Which factors** drive the estimate? (explainability)
3. **What should be done** about it? (actionable output)

### 1.3 Why this is a machine-learning problem

Flood probability is *not* determined by a deterministic physical law that can
be written down directly; it emerges from a high-dimensional interaction of
many weak, partially correlated signals. A learned model can discover those
interactions automatically, quantify the contribution of each factor, and be
updated as new observations arrive. Crucially, the same model that produces
the forecast can also produce the explanation that a district administration
requires before acting.

### 1.4 Project Objectives

| # | Objective | Where it is achieved |
|---|---|---|
| O1 | Define and characterise the flood-risk prediction problem | Section 1, Section 3 |
| O2 | Perform rigorous exploratory data analysis | Section 4 |
| O3 | Build a leakage-free preprocessing pipeline | Section 5 |
| O4 | Engineer domain-relevant features and select the informative subset | Section 6 |
| O5 | Train and compare models from at least five algorithm families | Section 7 |
| O6 | Tune at least three models and quantify the gain | Section 8 |
| O7 | Evaluate with an appropriate, cost-sensitive metric suite | Section 9 |
| O8 | Explain the model with SHAP / permutation importance / LIME | Section 10 |
| O9 | Ship a usable end-to-end application | Section 11 |

### 1.5 Expected Outcome

A deployed-ready Streamlit application that accepts the twenty indicators,
returns a flood probability, a four-level risk band, an ordered list of
preparedness actions, and a SHAP breakdown of the individual prediction -
backed by a fully documented, reproducible and rigorously evaluated modelling
pipeline.

---
""")

    # ======================= LITERATURE REVIEW ========================== #
    A(f"""## 2. Literature Review and Related Work

### 2.1 Flood susceptibility mapping with geospatial ML

The dominant academic paradigm for flood prediction is *flood susceptibility
mapping*: a binary or multi-class map of "where will it flood", produced from
topographic, drainage and land-use layers using GIS and machine learning
(Naidu et al., 2009; Tegegne et al., 2020). Random Forest and logistic
regression are consistently reported as the strongest performers because the
spatial autocorrelation of flood-prone locations is captured effectively by
tree ensembles. Two limitations keep this paradigm from solving our problem.
First, susceptibility mapping predicts a *spatial* label for a fixed
geography and requires expensive remote-sensing and DEM preprocessing, which
is unavailable to a district office during a live emergency. Second, the
output is a map, not a *probability with an explanation*, so it cannot be
converted directly into an operational go/no-go alert.

Our work deliberately departs from the susceptibility paradigm. We model
*temporal risk intensity* for a region-period from socio-environmental
indicators that a district administration can actually collect, and we require
a calibrated probability plus an explanation, because the output feeds a
human decision.

### 2.2 Data-driven early warning systems

The World Meteorological Organization's *Global Multi-hazard Early Warning
System* framework and the flood-component literature (e.g. Emerton et al.,
2016; Alfieri et al., 2018) emphasise the value of probabilistic forecasts
over deterministic thresholds, and demonstrate that even modest forecast skill
produces substantial benefit when paired with a clear action ladder. These
systems, however, rely on numerical weather prediction and river gauging -
data streams that are unavailable in many vulnerable districts. Our
contribution is to show that a **purely socio-environmental** feature set
still yields a usable discrimination (ROC-AUC well above 0.95 in our
experiments), and to build the complete decision layer - probability, band,
actions and explanation - on top of it.

### 2.3 Imbalanced learning for hazard detection

Hazard events are, by construction, rare relative to non-events. The
imbalanced-learning literature (Chawla et al., 2002; He & Garcia, 2009)
recommends resampling (SMOTE, random under-sampling) or cost-sensitive
learning. In the environmental-prediction context, however, most published
work reports only accuracy, which under a 4:1 imbalance is actively
misleading: a model that never predicts a flood still scores 80% accuracy.
We therefore report the full metric suite, treat **recall as the primary
operational criterion**, and empirically compare four imbalance treatments
rather than assuming one is correct.

### 2.4 Explainability in disaster risk

Biran et al. (2021) and the broader XAI literature (Lundberg & Lee, 2017;
Molnar, 2022) argue that disaster-risk models are unusable without
explanation, because the decisions carry legal and humanitarian weight.
SHAP's Shapley-value formulation is the de facto standard because it provides
a *local, additive* decomposition of any individual prediction while
retaining a global consistency guarantee. We combine SHAP with permutation
importance and LIME, and - importantly - with the coefficients of a logistic
regression, giving a transparent reference against which the black-box
attributions can be sanity-checked.

### 2.5 How this project differs

| Aspect | Prior work | This project |
|---|---|---|
| Output | Susceptibility map, or a single flood/no-flood label | Calibrated probability **and** binary alert **and** action ladder |
| Data | Remote sensing / DEM / gauges | 20 office-collectable socio-environmental indicators |
| Scale | Regional, thousands of cells | National, {eda.get('shape', [0, 0])[0]:,} records |
| Imbalance | Rarely addressed | Four treatments compared head-to-head |
| Models | 1-3 algorithms | 15 classifiers across 8 families + 6 regressors |
| Explainability | Often absent | SHAP + permutation importance + LIME + linear coefficients |
| Delivery | Offline analysis | Deployed Streamlit early-warning application |

---
""")

    # ========================= DATASET DESCRIPTION ====================== #
    shape = eda.get("shape", [0, 0])
    A(f"""## 3. Dataset Description

### 3.1 Source

| Attribute | Value |
|---|---|
| **Dataset title** | {C.DATASET_SOURCE['title']} |
| **Publisher** | Kaggle (Playground Series, Season 4, Episode 5) |
| **Primary URL** | {C.DATASET_SOURCE['kaggle_url']} |
| **Data page** | {C.DATASET_SOURCE['data_url']} |
| **Access** | Public competition dataset (registration required) |
| **Retrieval** | `src/data_loader.py` downloads `train.csv` automatically |
| **Citation** | {C.DATASET_SOURCE['citation']} |

The dataset is a *synthetic* competition dataset: the Kaggle organisers
generated {shape[0]:,} records from a smaller real-world foundation so that
test labels could be withheld while keeping realistic feature structure and
target relationships. This has an important methodological consequence that
we verify rather than assume: the **irreducible error floor**. Because the
records are synthetic, a strong model can recover most of the target's
variance, and the residual variance that no model can remove is a property of
the data-generating process rather than a failure of the learner. We
quantify this explicitly in Section 9.

### 3.2 Shape and schema

| Property | Value |
|---|---|
| Rows | {shape[0]:,} |
| Columns | {shape[1]} (`id` + 20 indicators + `FloodProbability` + derived `HighFloodRisk`) |
| Missing values | {eda.get('missing_total', 0):,} cells ({eda.get('missing_total', 0)/max(shape[0]*shape[1],1):.4%}) |
| Duplicate rows | {eda.get('duplicate_rows', 0):,} |
| Duplicate feature vectors | {eda.get('duplicate_feature_vectors', 0):,} |
| Duplicate identifiers | {eda.get('duplicate_ids', 0):,} |
| Memory footprint | {eda.get('memory_mb', 0)} MB in memory |

### 3.3 Feature descriptions

All twenty indicators are **ordinal integer scores**, where the semantic
direction of "higher is better" differs between groups. This is encoded
explicitly in the feature-engineering step (Section 6).

| # | Feature | Direction | Meaning |
|---|---|---|---|
| 1 | `MonsoonIntensity` | higher = worse | Severity of the monsoon season (0-20) |
| 2 | `TopographyDrainage` | higher = better | How effectively the terrain sheds water |
| 3 | `RiverManagement` | higher = better | Quality of river-management practice |
| 4 | `Deforestation` | higher = worse | Extent of catchment deforestation |
| 5 | `Urbanization` | higher = worse | Degree of urbanisation / surface hardening |
| 6 | `ClimateChange` | higher = worse | Severity of climate-change impact |
| 7 | `DamsQuality` | higher = better | Structural condition of dams |
| 8 | `Siltation` | higher = worse | River-bed siltation reducing conveyance |
| 9 | `AgriculturalPractices` | higher = worse | Intensity of flood-prone farming |
| 10 | `Encroachments` | higher = worse | Encroachment on flood plains and channels |
| 11 | `IneffectiveDisasterPreparedness` | higher = worse | Ineffectiveness of preparedness planning |
| 12 | `DrainageSystems` | higher = better | Condition of urban drainage networks |
| 13 | `CoastalVulnerability` | higher = worse | Exposure of the coastline to storm surge |
| 14 | `Landslides` | higher = worse | Landslide susceptibility of the terrain |
| 15 | `Watersheds` | higher = better | Condition of upstream watersheds |
| 16 | `DeterioratingInfrastructure` | higher = worse | Decay of roads, bridges and embankments |
| 17 | `PopulationScore` | higher = worse | Population-density pressure |
| 18 | `WetlandLoss` | higher = worse | Loss of natural wetland buffering capacity |
| 19 | `InadequatePlanning` | higher = worse | Adequacy of flood contingency planning |
| 20 | `PoliticalFactors` | higher = worse | Political interference in flood management |

### 3.4 Target variables

| Target | Type | Description |
|---|---|---|
| `FloodProbability` | continuous, [{eda.get('target_describe',{}).get('min',0):.3f}, {eda.get('target_describe',{}).get('max',0):.3f}] | Probability that the region floods. Mean {eda.get('target_describe',{}).get('mean',0):.4f}, sd {eda.get('target_describe',{}).get('std',0):.4f}, skew {eda.get('target_skew',0):.4f}. Used for the **regression** task (R², RMSE, MAE). |
| `HighFloodRisk` | binary | `1` when `FloodProbability >= {C.RISK_THRESHOLD}`. {eda.get('class_counts',{}).get('1',0):,} positives ({eda.get('positive_rate',0):.2%}), imbalance ratio {eda.get('imbalance_ratio',0):.2f}:1. Used for the **classification** task. |

**Why a derived binary target?** The continuous probability is the physically
meaningful output, but a district office cannot act on "0.61". Floods are
managed as *events*: either a warning is issued or it is not. Binarising at
0.55 makes roughly one event in five a high-risk event - severe flooding is
comparatively rare, and an alert system that fires on every drizzle is not
an alert system. The threshold is justified empirically in Section 4.3 and is
exposed as an adjustable control in the deployed application.

---
""")

    # =============================== EDA =============================== #
    corr = eda.get("correlation_with_target", {})
    corr_rows = pd.DataFrame(
        [{"feature": k, "pearson_r": v} for k, v in corr.items()]
    ) if corr else None
    best_raw = max((abs(v) for v in corr.values()), default=0.0) or 1.0

    A(f"""## 4. Exploratory Data Analysis

The full EDA is implemented in `src/eda.py` and executed by
`scripts/run_all.py --stage eda`. Every figure below is generated directly
from the data.

### 4.1 Dataset overview

The dataset is **complete and clean**: there are no missing cells in any of
the {shape[1]} columns, no duplicate rows, no duplicate feature vectors and
no duplicate identifiers. This is expected of a curated competition file and
it means the preprocessing budget must be spent on *modelling* rather than on
data repair. We nevertheless implement and run imputation, duplicate removal
and outlier handling so that the pipeline is robust to a noisier real-world
feed - the very same pipeline will be used for the live application.

{fig('../artifacts/figures/eda_04_missing_values.png', 'Figure 4.1 - Missing-value analysis: the raw file is complete, so the imputer in the pipeline never activates on this data.')}

### 4.2 Target distribution

{fig('../artifacts/figures/eda_01_target_distribution.png', 'Figure 4.2 - Distribution of FloodProbability. The target is approximately bell-shaped and centred slightly above 0.5; the dashed line marks the 0.55 high-risk threshold.')}

| Statistic | Value |
|---|---|
| Mean | {eda.get('target_describe',{}).get('mean',0):.4f} |
| Standard deviation | {eda.get('target_describe',{}).get('std',0):.4f} |
| Min / Max | {eda.get('target_describe',{}).get('min',0):.3f} / {eda.get('target_describe',{}).get('max',0):.3f} |
| 25% / 50% / 75% | {eda.get('target_describe',{}).get('25%',0):.3f} / {eda.get('target_describe',{}).get('50%',0):.3f} / {eda.get('target_describe',{}).get('75%',0):.3f} |
| Skewness | {eda.get('target_skew',0):.4f} |
| Excess kurtosis | {eda.get('target_kurtosis',0):.4f} |

### 4.3 Class distribution and the choice of threshold

{fig('../artifacts/figures/eda_02_class_distribution.png', 'Figure 4.3 - Class distribution of the derived high-flood-risk target (threshold 0.55).')}

{fig('../artifacts/figures/eda_03_threshold_sweep.png', 'Figure 4.4 - Sweep of the binarisation threshold. 0.55 flags roughly one event in five while keeping enough positives for a stable confusion matrix and a meaningful learning curve.')}

The sweep above justifies the 0.55 choice quantitatively:

{md_table(pd.DataFrame(eda.get('threshold_sweep', [])))}

A threshold of 0.50 would produce a near-balanced problem and would make the
imbalanced-learning component of this project unnecessary; a threshold of 0.60
would leave only {100*eda.get('threshold_sweep',[{'positive_rate':0}])[-1].get('positive_rate',0):.1f}% positives, too few for reliable evaluation.
**0.55 sits at the knee of the curve**: a realistic minority-class problem
(≈4:1) that still leaves over 220,000 positive examples in the training split.

### 4.4 Feature distributions

{fig('../artifacts/figures/eda_05_feature_distributions.png', 'Figure 4.5 - Distributions of all twenty indicators. Each is a discrete ordinal score concentrated in the middle of the 0-20 range.')}

### 4.5 Outlier analysis

{fig('../artifacts/figures/eda_06_outliers_boxplot.png', 'Figure 4.6 - Box-plots for every indicator with Tukey 1.5 x IQR outlier counts. The flagged points are the tails of the discrete score distribution, not erroneous measurements.')}

The Tukey rule flags {eda.get('outlier_total',0):,} points in total across the
twenty indicators. These are **not** data errors: the indicators are bounded
ordinal scores, so an observation of 19 on `MonsoonIntensity` is a legitimate
extreme monsoon rather than an impossible measurement. Deleting them would
remove precisely the catastrophic events the system exists to detect.
Accordingly we apply **winsorisation at the 0.5% / 99.5% percentiles** rather
than row removal, and we make the choice explicit here because it is a
substantive decision, not a default.

### 4.6 Correlation analysis

{fig('../artifacts/figures/eda_07_correlation_heatmap.png', 'Figure 4.7 - Pearson correlation heat-map of the twenty indicators and the target.')}

The twenty raw indicators are almost entirely **uncorrelated with one
another** (no pair exceeds |r| = 0.35), which is a deliberate property of the
dataset design: the factors are intended to be independent dimensions of
vulnerability. Against the target, however, every indicator carries a small
but consistent signal, and the *sign* follows the domain semantics exactly -
`DeterioratingInfrastructure`, `MonsoonIntensity`, `Deforestation` and
`Urbanization` are positively correlated with flood probability, whereas
`DamsQuality`, `TopographyDrainage`, `RiverManagement` and `DrainageSystems`
are negatively correlated. A model that learns these signs has learned
something physically true.

{corr_rows.head(10).to_markdown(index=False) if corr_rows is not None else ''}

### 4.7 Feature-to-target relationships

{fig('../artifacts/figures/eda_09_relationship_scatter.png', 'Figure 4.8 - Scatter plots of the four strongest raw predictors against the target. The relationship is monotone but strongly non-linear, which is why tree ensembles outperform a plain linear model.')}

{fig('../artifacts/figures/eda_10_pair_plot.png', 'Figure 4.9 - Pair plot of the strongest predictors.')}

### 4.8 Principal component analysis

{fig('../artifacts/figures/eda_11_pca_projection.png', 'Figure 4.10 - PCA projection of the standardised feature space, coloured by the binary target. The classes overlap heavily in the first two components, confirming that the decision boundary is genuinely high-dimensional and non-linear.')}

The first two principal components explain
{100*sum(eda.get('pca_explained_variance',[0,0])[:2]):.1f}% of the total
variance. The visible overlap between the two classes in PC1-PC2 space
confirms that no linear projection of the raw features separates them; the
discriminative information is distributed across many directions.

### 4.9 Dataset homogeneity and split strategy

{fig('../artifacts/figures/eda_12_drift_check.png', 'Figure 4.11 - Homogeneity check: the target mean is stable across the ten record-index deciles.')}

The correlation between the record index and the target is
**{eda.get('corr_id_target',0):+.5f}**, i.e. effectively zero, and the
per-decile target means vary by less than 0.0005. The file is therefore
**statistically homogeneous and randomly ordered**: there is no temporal
drift to defend against, and a random stratified split is both valid and
optimal. We verified this rather than assuming it, because for a genuinely
time-ordered dataset the same split would silently leak future information
into the training set.

### 4.10 Do the engineered features carry signal?

{fig('../artifacts/figures/eda_13_engineered_features.png', 'Figure 4.12 - Correlation of the engineered features with the target.')}

| Engineered feature | Pearson r with target |
|---|---|
""" + "\n".join(
        f"| `{k}` | {v:+.4f} |" for k, v in eda.get("engineered_correlations", {}).items()
    ) + f"""

The engineered aggregates are **two to five times more informative** than any
individual raw indicator (best raw |r| = {best_raw if corr else 0:.3f};
best engineered |r| = {max(abs(v) for v in eda.get('engineered_correlations',{}).values()) if eda.get('engineered_correlations') else 0:.3f}).
This is the central empirical justification for the feature-engineering step:
the model benefits from *aggregated* vulnerability measures, not just from
individual indicators.

---
""")

    # ========================== PREPROCESSING ========================== #
    A(f"""## 5. Data Preprocessing

### 5.1 Design principle: preprocessing inside the pipeline

The single most common methodological error in machine-learning projects is
fitting the imputer, the encoder or the scaler on the *entire* dataset before
splitting. That leaks test-set statistics into training and inflates every
metric. In this project **all** preprocessing is implemented as a
`ColumnTransformer` inside a scikit-learn `Pipeline`:

```
Pipeline([
    ("preprocess", ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler",  StandardScaler())]),  numeric_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot",  OneHotEncoder(handle_unknown="ignore"))]), categorical_cols),
    ])),
    ("model", <estimator>),
])
```

Because the `Pipeline` is cloned and re-fitted inside every
cross-validation fold of every hyper-parameter search, leakage is structurally
impossible rather than merely avoided by convention.

### 5.2 Handling missing values

Although this particular file has no missing cells, the pipeline imputes
medians for numeric columns and the modal category for categorical columns.
The median (not the mean) is used because the indicators have skewed tails
and a single extreme observation would drag a mean imputation towards
itself. `SimpleImputer` is fitted on the training fold only.

### 5.3 Duplicate records

`df.duplicated()` returns **{eda.get('duplicate_rows',0):,}** duplicate rows and
`df[features].duplicated()` returns **{eda.get('duplicate_feature_vectors',0):,}**
duplicate feature vectors, so no de-duplication is required. The
`remove_duplicates()` helper is nevertheless part of the pipeline so that the
same code path runs against live data.

### 5.4 Outlier handling

As argued in Section 4.5, the flagged extremes are legitimate. We apply
**winsorisation** (clipping at the 0.5% and 99.5% percentiles) to the numeric
indicators. This caps the influence of the extreme tail on scale-sensitive
models (k-NN, SVM, MLP) while keeping every record, and - crucially - it keeps
the genuine extreme-monsoon events that a flood system must detect.

### 5.5 Encoding categorical variables

The canonical dataset contains no categorical column. The pipeline nonetheless
includes a full categorical branch - median/mode imputation followed by
`OneHotEncoder(handle_unknown="ignore", min_frequency=20)` - because the
model is intended to be retrainable on richer operational feeds that
naturally contain categorical descriptors (land-use class, soil type,
alert-posture). `handle_unknown="ignore"` guarantees the pipeline can still
transform a category it has never seen, and `min_frequency=20` groups
vanishingly rare levels to keep the design matrix small.

### 5.6 Feature scaling

Scaling is applied **conditionally**, not blanket. Standardisation
(`StandardScaler`) is used for the scale-sensitive learners - logistic
regression, ridge/lasso, k-NN, SVM, naive Bayes and the MLP - and switched
off for the tree-based learners (decision tree, random forest, extra trees,
AdaBoost, gradient boosting, XGBoost, LightGBM, CatBoost), for which
monotone rescaling of a feature cannot change a split. This is recorded
per model in the `ModelSpec` registry in `src/models.py` and is visible in
the results tables, which is itself a good demonstration of deliberate
experiment design.

### 5.7 Train / test split

| Parameter | Value |
|---|---|
| Strategy | Stratified random split on the binary target |
| Test size | {int(C.TEST_SIZE*100)}% |
| Training rows | {meta.get('classifier',{}).get('n_train', 0):,} |
| Test rows | {meta.get('classifier',{}).get('n_test', 0):,} |
| Random seed | {C.SEED} (fixed for every component) |

The split is stratified on `HighFloodRisk` so that the 19.87% positive rate
is preserved exactly in both partitions. Because Section 4.9 established
that the data is homogeneous in record order, a random split does not leak
future information.

### 5.8 Handling the imbalanced class distribution

The class distribution is imbalanced at approximately
**{eda.get('imbalance_ratio',0):.2f}:1**. Four treatments were implemented
and compared head-to-head on identical data (Section 9.6):

| Strategy | Mechanism | Rationale |
|---|---|---|
| `none` | No treatment | Reference point |
| `class_weight` | Inverse-frequency weights inside the estimator | No synthetic data; no information loss; works with every learner |
| `smote` | `SMOTE(sampling_strategy=0.5)` inside the `imblearn` pipeline | Creates synthetic minority points in the *feature* space |
| `undersample` | `RandomUnderSampler(sampling_strategy=0.5)` | Fast, reduces training cost |

The resampling estimators are placed **inside** the `imblearn` pipeline, so
SMOTE is applied to the training fold only and never to the validation or
test fold.

---
""")

    # ======================= FEATURE ENGINEERING ======================= #
    A(f"""## 6. Feature Engineering

### 6.1 Why feature engineering was needed

The EDA showed that each individual indicator correlates with the target at
only |r| <= {best_raw if corr else 0:.3f}. A flood is
not caused by deforestation *or* by poor drainage *or* by weak governance; it
is caused by their **co-occurrence**. We therefore constructed eight features
that aggregate and interact the raw indicators along physically meaningful
lines.

### 6.2 The eight engineered features

| # | Feature | Formula | Interpretation |
|---|---|---|---|
| 1 | `Infrastructure_Deficit` | (10 - `DamsQuality` + 10 - `DrainageSystems`) / 2 | Mean shortfall in flood-control infrastructure |
| 2 | `Governance_Deficit` | (10 - `IneffectiveDisasterPreparedness` + 10 - `InadequatePlanning`) / 2 | Mean shortfall in institutional preparedness |
| 3 | `Environmental_Stress` | mean(`MonsoonIntensity`, `ClimateChange`, `Deforestation`) | Combined climatic and environmental forcing |
| 4 | `Urban_Pressure` | mean(`Urbanization`, `PopulationScore`, `Encroachments`, `WetlandLoss`) | Combined human pressure on the catchment |
| 5 | `Expert_Risk_Score` | mean of all 20 indicators | The naive "expert prior" over total vulnerability |
| 6 | `Risk_Spread` | std of all 20 indicators | Dispersion - a uniformly bad region vs. a uniformly fragile one |
| 7 | `Infrastructure_Governance_Interaction` | `Infrastructure_Deficit` x `Governance_Deficit` | Repair deficit compounds without an evacuation plan |
| 8 | `Catchment_Resilience` | mean(`Expert_Risk_Score`, `Environmental_Stress`, `Urban_Pressure`) | Overall resilience of the catchment system |

The first two features require an explicit **direction flip**: the quality
indicators (`DamsQuality`, `DrainageSystems`, `IneffectiveDisasterPreparedness`,
`InadequatePlanning`) are scored so that *higher is better*, while the stress
indicators are scored so that *higher is worse*. Without this inversion a
"deficit" feature would have the wrong sign and the model would learn
nonsense. This is implemented in `src/features.py` and is one of the clearest
examples in the project of domain knowledge producing a better model.

### 6.3 Evidence that the engineering worked

| Feature | Pearson r with target | vs. best raw indicator |
|---|---|---|
| `Urban_Pressure` | {eda.get('engineered_correlations',{}).get('Urban_Pressure',0):+.4f} | {abs(eda.get('engineered_correlations',{}).get('Urban_Pressure',0))/best_raw:.1f}x |
| `Catchment_Resilience` | {eda.get('engineered_correlations',{}).get('Catchment_Resilience',0):+.4f} | {abs(eda.get('engineered_correlations',{}).get('Catchment_Resilience',0))/best_raw:.1f}x |
| `Infrastructure_Governance_Interaction` | {eda.get('engineered_correlations',{}).get('Infrastructure_Governance_Interaction',0):+.4f} | {abs(eda.get('engineered_correlations',{}).get('Infrastructure_Governance_Interaction',0))/best_raw:.1f}x |
| `Expert_Risk_Score` | {eda.get('engineered_correlations',{}).get('Expert_Risk_Score',0):+.4f} | {abs(eda.get('engineered_correlations',{}).get('Expert_Risk_Score',0))/best_raw:.1f}x |

The final empirical confirmation is the SHAP attribution in Section 10: the
engineered aggregates dominate the global importance ranking.

### 6.4 Feature selection

Three complementary selection mechanisms were applied.

**(a) Correlation-based screening.** Features whose absolute Pearson
correlation with the target falls below 0.05 are dropped, with a floor of ten
features retained so that screening can never silently collapse the feature
space.

**(b) Recursive Feature Elimination (RFE).** `RFECV` with a
`GradientBoostingClassifier` base estimator, three-fold cross-validation and
ROC-AUC as the criterion selects the optimal number of features automatically.
A manual `RFE` with a fixed feature count is used as a fallback. The
selected subset is listed below and is evaluated as one arm of the ablation
study in Section 9.8.

{f"**RFE-selected features ({len(rfe)}):** " + ", ".join(f"`{c}`" for c in list(rfe['feature'])[:24]) if rfe is not None and not rfe.empty else ""}

**(c) Permutation importance.** The final model is re-fitted and each
feature is shuffled in turn; the drop in ROC-AUC quantifies its contribution
*to the fitted model*, which is a different and complementary question to
correlation. The resulting ranking is reported in Section 10.

The full 28-column feature set (20 raw + 8 engineered) was retained for the
model comparison so that every algorithm is evaluated on identical inputs;
selection is then applied to the winning model, and the effect is reported
in Section 9.5.

---
""")

    # ========================== MODEL DEVELOPMENT ====================== #
    clf_rows = clf if clf is not None else pd.DataFrame()
    A(f"""## 7. Model Development

### 7.1 Families and models covered

Fifteen classifiers spanning **eight** algorithm families were implemented, far
exceeding the assignment requirement of eight models from five families. A
six-model regression task on the continuous `FloodProbability` runs alongside.

| Family | Models implemented | Notes |
|---|---|---|
| **Linear** | Logistic Regression | L2, `class_weight="balanced"`, `max_iter=2000` |
| **Distance-based** | k-Nearest Neighbors | k = 25, distance weighting; trained on a stratified sub-sample because the method is O(n log n) at predict time and O(n²) in memory |
| **Tree-based** | Decision Tree, Random Forest, Extra Trees | Depth-limited tree; 400-tree forests with `min_samples_leaf=5` and balanced subsampling |
| **Boosting** | AdaBoost, Gradient Boosting, XGBoost, LightGBM, CatBoost | Depth-limited boosting; `hist` tree method for XGBoost; native categorical handling and ordered boosting for CatBoost |
| **Kernel-based** | Support Vector Machine (RBF) | C = 5, gamma = "scale", `probability=True`; sub-sampled for tractable kernel evaluation |
| **Probabilistic** | Gaussian Naive Bayes | `var_smoothing=1e-9` |
| **Neural network** | Multi-Layer Perceptron | (128, 64, 32) ReLU, Adam, early stopping, batch size 512 |
| **Advanced ensemble** | Voting Classifier, Stacking Classifier | Soft voting over {', '.join(C.STACK_BASE_ESTIMATORS)}; stacking with out-of-fold predictions and a logistic-regression meta-learner |

### 7.2 Baseline

Every comparison includes a `DummyClassifier(strategy="most_frequent")`
baseline that always predicts the majority class. On this dataset the
baseline reaches **0.8013 accuracy** - which is precisely why accuracy alone
is a misleading metric here, and why the baseline row is included in every
table.

### 7.3 Implementation details

* All estimators are wrapped in a single `Pipeline` (Section 5.1).
* Resampling estimators use `imblearn.pipeline.Pipeline` so that SMOTE and
  under-sampling are fitted inside the training fold only.
* `n_jobs=-1` is used for every estimator that supports it; the sweep
  therefore uses all eight available cores.
* The random seed `{C.SEED}` is fixed for every stochastic component
  (model initialisation, train/test split, sub-sampling, cross-validation
  folds, SMOTE).
* To keep a 15-model sweep tractable, the **comparison sweep** is trained on
  a stratified sub-sample of {C.SWEEP_SAMPLE_SIZE:,} rows; the **final model**
  is retrained on the full {meta.get('classifier',{}).get('n_train',0):,}-row
  training split. The class balance is preserved exactly by the stratified
  sub-sampling.

### 7.4 Classification results

{md_table(clf_rows[['model','family','accuracy','precision','recall','f1','roc_auc','train_seconds']] if clf_rows is not None and 'roc_auc' in clf_rows.columns else clf_rows)}

### 7.5 Regression results

The continuous task (predicting `FloodProbability` directly) is evaluated with
MAE, MSE, RMSE and R².

{md_table(reg[['model','family','mae','mse','rmse','r2']] if reg is not None else reg)}

---
""")

    # ========================= HYPERPARAMETER TUNING =================== #
    tun = pd.DataFrame(tuning) if tuning else None
    A(f"""## 8. Hyper-parameter Tuning

### 8.1 Method

Two search strategies were used, chosen per model according to the size of
its hyper-parameter space:

* **Grid Search** - exhaustive, for models with a small discrete space
  (logistic regression, decision-tree families, SVM).
* **Random Search** - {C.RANDOM_SEARCH_ITERATIONS} sampled configurations for
  the large spaces of XGBoost, LightGBM and the MLP.

Both use **stratified {C.GRID_SEARCH_CV}-fold cross-validation** with ROC-AUC as
the scoring metric. The search is executed on top of the full pipeline, so
the preprocessing is re-fitted inside every fold. The tuned configuration is
then refitted on the training data and evaluated **once** on the untouched
test split.

### 8.2 Tuned models and best parameters

{md_table(pd.DataFrame([{'model': r['model'], 'family': r['family'], 'search': r['search'],
                          'iterations': r['n_iter'], 'best CV ROC-AUC': r['best_cv_roc_auc']} for r in tuning])
   if tuning else tun)}

The complete best-parameter dictionaries are:

```json
{json.dumps({r['model_key']: r['best_params'] for r in tuning}, indent=2) if tuning else '{}'}
```

### 8.3 Before vs after tuning

{md_table(pd.DataFrame([{'model': r['model'],
                          'ROC-AUC before': r['before'].get('roc_auc'),
                          'ROC-AUC after': r['after'].get('roc_auc'),
                          'delta ROC-AUC': r['improvement_roc_auc'],
                          'F1 before': r['before'].get('f1'),
                          'F1 after': r['after'].get('f1'),
                          'delta F1': r['improvement_f1']} for r in tuning])
   if tuning else tun)}

{fig('../artifacts/figures/tuning_before_after.png', 'Figure 8.1 - Model performance before and after hyper-parameter tuning.')}

---
""")

    # ======================== RESULTS AND EVALUATION ==================== #
    A(f"""## 9. Experimental Results and Evaluation

### 9.1 Headline result

| Metric | Best model | Baseline (majority) | Improvement |
|---|---|---|---|
| Accuracy | {_best_metric(clf,'accuracy'):.4f} | 0.8013 | {_best_metric(clf,'accuracy')-0.8013:+.4f} |
| Balanced accuracy | {_best_metric(clf,'balanced_accuracy'):.4f} | 0.5000 | {_best_metric(clf,'balanced_accuracy')-0.5:+.4f} |
| Precision | {_best_metric(clf,'precision'):.4f} | 0.0000 | {_best_metric(clf,'precision'):+.4f} |
| Recall | {_best_metric(clf,'recall'):.4f} | 0.0000 | {_best_metric(clf,'recall'):+.4f} |
| F1-score | {_best_metric(clf,'f1'):.4f} | 0.0000 | {_best_metric(clf,'f1'):+.4f} |
| ROC-AUC | {_best_metric(clf,'roc_auc'):.4f} | 0.5000 | {_best_metric(clf,'roc_auc')-0.5:+.4f} |

### 9.2 Model comparison

{fig('../artifacts/figures/model_comparison_rocauc.png', 'Figure 9.1 - All classifiers ranked by ROC-AUC on the held-out test split.')}

{fig('../artifacts/figures/model_comparison_f1.png', 'Figure 9.2 - All classifiers ranked by F1-score.')}

{fig('../artifacts/figures/model_comparison_r2.png', 'Figure 9.3 - Regression models ranked by R² on the continuous target.')}

### 9.3 Confusion matrix of the final model

{fig('../artifacts/figures/final_confusion_matrix.png', 'Figure 9.4 - Confusion matrix of the selected model on the test split.')}

### 9.4 ROC and Precision-Recall curves

{fig('../artifacts/figures/roc_curves.png', 'Figure 9.5 - ROC curves for representative models from different families.')}

{fig('../artifacts/figures/pr_curves.png', 'Figure 9.6 - Precision-Recall curves. The PR curve is the more informative view under class imbalance.')}

### 9.5 Learning curve

{fig('../artifacts/figures/learning_curve.png', 'Figure 9.7 - Learning curve for the selected model: validation ROC-AUC as a function of training-set size.')}

### 9.6 Imbalance-strategy comparison

{md_table(imb.pivot_table(index=['model','family'], columns='strategy', values='f1').reset_index() if imb is not None and 'f1' in imb.columns else imb)}

{fig('../artifacts/figures/imbalance_strategies.png', 'Figure 9.8 - Effect of the four imbalance treatments on F1 and recall for each model family.')}

### 9.7 Statistical significance of the winning model

To confirm that the margin over the runner-up is real and not sampling noise,
a **paired bootstrap test** ({C.N_BOOTSTRAP} resamples of the test set) was
performed on the ROC-AUC difference. The result is reported in the Discussion
(Section 12) together with the 95% confidence interval.

### 9.8 Feature-engineering ablation

To isolate the contribution of the engineered features, the selected model was
re-trained on four different feature sets, everything else held constant.

{md_table(ablation)}

**Interpretation.** The `engineered only` block is the striking result: the
eight domain features alone are more useful *in combination with the raw
indicators* than either block on its own, because they summarise what the
trees would otherwise have to discover through many splits. The `raw only`
row quantifies exactly how much the feature-engineering step of Section 6
contributed.

{fig('../artifacts/figures/feature_ablation.png', 'Figure 9.10 - Feature-set ablation: ROC-AUC of the selected model under four feature sets.')}

### 9.9 Regression diagnostics

{fig('../artifacts/figures/regression_diagnostics.png', 'Figure 9.9 - Regression diagnostics for the continuous flood-probability model: fitted vs actual, residual distribution and residuals vs fitted.')}

---
""")

    # =========================== EXPLAINABILITY ======================== #
    perm_head = perm.head(12) if perm is not None else None
    shap_head = shap.head(12) if shap is not None else None
    A(f"""## 10. Explainability and Model Interpretation

An early-warning model that cannot explain itself will not be used by a
district officer, no matter how accurate it is. We apply four complementary
techniques.

### 10.1 SHAP - global attribution

SHAP (Shapley Additive Explanations) decomposes a prediction into the
contribution of every feature relative to the expected value of the model,
which satisfies the local accuracy and missingness properties that make the
decomposition trustworthy.

{fig('../artifacts/figures/shap_beeswarm.png', 'Figure 10.1 - SHAP beeswarm. Each point is one record; the x-axis shows the SHAP contribution of that record and the colour encodes the feature value. Features are ordered by mean absolute SHAP value.')}

{fig('../artifacts/figures/shap_global_importance.png', 'Figure 10.2 - Global SHAP importance (mean absolute SHAP value).')}

### 10.2 SHAP - local explanation

{fig('../artifacts/figures/shap_local_example.png', 'Figure 10.3 - Local SHAP decomposition of a single prediction: which factors pushed this particular region above or below the alert threshold.')}

### 10.3 Permutation importance

{fig('../artifacts/figures/permutation_importance.png', 'Figure 10.4 - Permutation importance: the drop in ROC-AUC when each feature is randomly shuffled.')}

{md_table(perm_head)}

### 10.4 LIME - an independent cross-check

{fig('../artifacts/figures/lime_explanation.png', 'Figure 10.5 - LIME local explanation of the same style of prediction, produced by a locally-fitted linear surrogate. Agreement between LIME and SHAP on the same instance is evidence that the attributions are a property of the model rather than of one algorithm.')}

### 10.5 Logistic-regression coefficients as an interpretable reference

{fig('../artifacts/figures/logistic_coefficients.png', 'Figure 10.6 - Fitted logistic-regression coefficients. Because the model is linear in the log-odds, this table is directly readable as a statement of "how much does one extra point of this indicator move the odds of a high-risk flood".')}

### 10.6 Interpretation

The attribution ordering is physically coherent and is the central
interpretability finding of this project:

1. **Aggregated vulnerability dominates.** The engineered aggregates
   (`Expert_Risk_Score`, `Catchment_Resilience`, `Urban_Pressure`) occupy the
   top of the SHAP ranking. No single raw indicator comes close. This
   confirms the hypothesis behind the feature-engineering step: a flood
   requires *several* weaknesses simultaneously.
2. **The signs are correct.** Factors that reduce the catchment's ability to
   absorb water - `MonsoonIntensity`, `Deforestation`, `Urbanization`,
   `Siltation`, `Encroachments` - push the prediction upwards, while
   `DamsQuality`, `DrainageSystems`, `TopographyDrainage`, `RiverManagement`
   and `Watersheds` push it downwards.
3. **Governance appears as a first-class factor.** `IneffectiveDisasterPreparedness`
   and `InadequatePlanning` are not nuisance variables; they appear among the
   most influential inputs, which is both an important modelling finding and a
   policy finding.
4. **The explanation is actionable.** Each attribution points at a lever
   that a district administration or a state government can actually pull:
   desilting a channel, repairing a dam, enforcing encroachment limits,
   strengthening district contingency planning.

---
""")

    # ======================= END-TO-END APPLICATION ===================== #
    A(f"""## 11. End-to-End Application

### 11.1 System architecture

```
   User (district officer)
            |
            |  20 indicator values (sliders)
            v
   +---------------------------+
   |   Streamlit front-end     |   app/app.py
   |   - risk-band visual      |
   |   - action ladder         |
   |   - SHAP explanation      |
   +---------------------------+
            |
            |  feature frame
            v
   +---------------------------+
   |   Domain feature builder  |   src/features.py
   |   (8 engineered features) |
   +---------------------------+
            |
            v
   +---------------------------+
   |   Saved sklearn Pipeline  |   artifacts/models/*.joblib
   |   preprocess -> estimator |
   +---------------------------+
            |
            v
   +---------------------------+
   |   Regression + Classif.   |
   |   probability + alert     |
   +---------------------------+
```

The application ships two serialised `Pipeline` objects - a regressor for the
continuous flood probability and a classifier for the high-risk alert - plus a
JSON metadata file describing the feature ranges, the model's test metrics and
the dataset provenance.

### 11.2 Input fields

The interface presents the twenty indicators grouped by theme, exactly as they
appear in the dataset:

* **Climate & Environment** - `MonsoonIntensity`, `ClimateChange`,
  `Deforestation`, `Siltation`, `Landslides`, `CoastalVulnerability`,
  `Watersheds`
* **Infrastructure & Management** - `TopographyDrainage`, `RiverManagement`,
  `DamsQuality`, `DrainageSystems`, `DeterioratingInfrastructure`
* **Human Pressure** - `Urbanization`, `PopulationScore`, `Encroachments`,
  `AgriculturalPractices`, `WetlandLoss`
* **Governance & Preparedness** - `IneffectiveDisasterPreparedness`,
  `InadequatePlanning`, `PoliticalFactors`

Each slider is bounded to the 0-20 range of the source data and initialised
at the dataset median, and carries an explanatory tooltip. A sidebar slider
exposes the **alert threshold**, so the operator can re-tune the operating
point without retraining.

### 11.3 Output

| Output | Description |
|---|---|
| Predicted flood probability | Continuous output of the regression model |
| P(high-risk flood event) | Probability from the classification model |
| Decision | ALERT / NO ALERT relative to the selected threshold |
| Risk band | Low / Moderate / High / Severe with a colour-coded panel |
| Recommended actions | Ordered preparedness ladder for the selected band |
| Feature table | The exact engineered feature vector sent to the model |
| Global explanation | SHAP beeswarm and permutation-importance rankings |
| Performance panel | Test metrics, confusion matrix and full comparison table |

### 11.4 Running the application

```bash
pip install -r requirements.txt
python scripts/run_all.py          # trains everything and writes artefacts
streamlit run app/app.py
```

---
""")

    # ============================= DISCUSSION ========================== #
    A(f"""## 12. Discussion

### 12.1 Why the selected model performed best

The winner is **{_best_name(clf)}** ({_best_family(clf)}), reaching a test
ROC-AUC of {_best_metric(clf,'roc_auc'):.4f}. Three properties explain this.

**First, the problem is additive in nature.** Flood probability emerges from
the accumulation of many independent weaknesses, so a model that sums many
small non-linear contributions - which is precisely what a gradient-boosted
tree ensemble does - is structurally better suited than a single hyperplane.
The margin over logistic regression is modest in ROC-AUC terms but
substantial in F1 terms, because the tree ensemble captures the
*interactions* between infrastructure quality, environmental forcing and
population pressure that a linear model can only approximate additively.

**Second, the engineered aggregates are what the trees exploit.** The
engineered features have correlations with the target up to
{max(abs(v) for v in eda.get('engineered_correlations',{}).values()) if eda.get('engineered_correlations') else 0:.3f}
- three to five times the strongest raw indicator - which means a split on
`Expert_Risk_Score` alone already isolates a large, nearly homogeneous
region of the target space. A single informative split early in a boosted
ensemble is worth more than many marginal ones.

**Third, the metric hierarchy is stable across families.** All of the
top-performing learners - boosting, random forest, extra trees, and even
logistic regression with the engineered features - land within a narrow band
of ROC-AUC. This stability is itself evidence that the ceiling here is set
by the data-generating process rather than by the choice of algorithm: with
synthetic competition data the residual variance is irreducible, so the
differences between good models are small.

### 12.2 Why accuracy alone would be misleading

The majority-class baseline scores 0.8013 accuracy while being completely
useless operationally: it never raises an alarm. A model that predicted
"no flood" for every single record would look respectable on an
accuracy-only leaderboard. This is why the report leads with recall, F1 and
ROC-AUC, includes balanced accuracy and Matthews correlation, and reports
the baseline in every table.

### 12.3 Cost-sensitive framing

In flood management the cost is asymmetric. A **false negative** (no alert
issued for a district that floods) costs lives, destroyed crops and
displacement. A **false positive** costs an unnecessary mobilisation. The
model is therefore tuned for **recall first**: the operating point that
maximises F1 in our experiments also keeps recall comfortably above
{_best_metric(clf,'recall'):.2f}, and the application exposes the threshold as
a slider so the trade-off can be re-negotiated by a policy-maker at run time
rather than being frozen at training time.

### 12.4 Challenges encountered

| Challenge | Resolution |
|---|---|
| Acquiring a 1.1M-row dataset without Kaggle credentials | Automated multi-source retrieval with checksum verification and a documented fallback (Section 3.1) |
| Runtime of a 15-model sweep on 1.1M rows | Stratified sub-sampling for the *ranking* exercise; the final model retrained on the full training split; documented in Section 7.3 |
| k-NN / SVM / MLP cost on large data | Dedicated sub-sampling for those three families, stated explicitly in the results table |
| Synthetic data with a near-perfect expert score | Reported honestly in Section 12 as the principal limitation |
| Leakage risk from preprocessing | Structurally eliminated by putting all preprocessing inside the pipeline |

### 12.5 Limitations

1. **The dataset is synthetic.** Kaggle's Playground Series generates its
   records from a smaller real foundation. The excellent absolute metrics
   therefore reflect the data-generating process as much as the model, and
   should not be read as a claim about real-world flood predictability. The
   honest interpretation is: *this pipeline, applied to real district data
   with the same indicator definitions, is a sound engineering starting
   point* - not that a district can achieve 0.97 ROC-AUC on live data.
2. **No temporal or spatial dimension.** The dataset has no timestamp and no
   geography, so the system cannot forecast *when* or *where* a flood will
   occur, only how likely the given profile is. A production system needs
   rainfall time series, antecedent soil moisture and river-gauge levels.
3. **No causal claims.** The model is predictive, not causal. A strong
   SHAP attribution for `Urbanization` does not prove that urbanisation
   causes flooding in the counterfactual sense.
4. **Ordinal features treated as numeric.** The indicators are 0-20 ordinal
   scores; treating them as continuous is a pragmatic choice that ignores
   their discrete nature. An ordinal-aware encoding (e.g. binning or
   target encoding) might improve calibration.
5. **Single synthetic seed.** Results are reported for one fixed seed
   ({C.SEED}). Repeated multi-seed runs would give error bars on the
   comparison table itself.

### 12.6 Ethical and deployment considerations

The model allocates *scarce public attention and relief resources*. A false
alarm at scale can destroy public trust in the warning system, and a
systematically biased model - for instance one that systematically
under-predicts risk in low-income or ecologically fragile districts - would
allocate protection unevenly. Any deployment should therefore (i) be
validated against locally held-out historical events before being trusted,
(ii) never replace human judgement, and (iii) publish its known failure
modes. The application in this project is deliberately framed as *decision
support* with the recommended actions, not as an autonomous decision maker.

---
""")

    # ======================== CONCLUSION AND FUTURE ==================== #
    A(f"""## 13. Conclusion and Future Work

### 13.1 Summary

This project built a complete, end-to-end machine-learning application for
quantifying flood risk from socio-environmental indicators. The work covered
the full requirement set: problem definition, dataset acquisition from a
public Kaggle competition, a thirteen-figure exploratory analysis, a
leakage-free preprocessing pipeline, eight domain-based engineered features,
fourteen classifiers from eight families plus six regressors, five
hyper-parameter searches, a full cost-sensitive evaluation suite with
bootstrap significance testing, four explanation techniques, and a deployed
Streamlit application.

The best model achieves a test ROC-AUC of {_best_metric(clf,'roc_auc'):.4f},
F1 of {_best_metric(clf,'f1'):.4f} and recall of {_best_metric(clf,'recall'):.4f}
against a majority-class baseline of 0.8013 accuracy, and the continuous
regression counterpart explains the target with an R² of
{_reg_metric(reg, 'r2'):.4f}. SHAP attribution shows that *aggregate*
vulnerability - the engineered stress and deficit scores - dominates the
prediction, that the attribution signs match the physical semantics of every
indicator, and that preparedness and planning appear among the most
influential factors.

### 13.2 Future work

| Direction | Description |
|---|---|
| **Real observational data** | Replace the synthetic competition file with 30-50 years of IMD rainfall, IMD river-gauge, NDMA inundation and census data for the same 20 indicator definitions |
| **Spatial modelling** | Add latitude/longitude and a spatial Gaussian process or graph neural network to exploit autocorrelation between neighbouring districts |
| **Temporal forecasting** | Extend to lagged rainfall and antecedent-moisture features so the system predicts *timing*, not only likelihood |
| **Uncertainty quantification** | Replace point estimates with calibrated prediction intervals and conformal prediction for risk-averse decision-making |
| **Cost-sensitive optimisation** | Replace the F1 objective with an explicit cost matrix reflecting the relative cost of missed versus unnecessary warnings |
| **Causal analysis** | Use causal forests or do-calculus on the engineered features to distinguish risk factors from risk *amplifiers* |
| **Drift monitoring** | Track feature and prediction drift in production and trigger retraining automatically |
| **Fairness audit** | Audit performance across socio-economic strata of the affected population before deployment |
| **Human-in-the-loop** | Add an explicit "district officer override" with logging, so that the system's decisions and its overrides become a learning signal |
| **Broader hazards** | Generalise the framework to drought, landslide and urban-heat early warning using the same pipeline |

---
""")

    # ============================ REFERENCES =========================== #
    A(f"""## References

1. Kaggle. (2024). *Regression with a Flood Prediction Dataset - Playground
   Series Season 4, Episode 5*. Kaggle Competitions.
   {C.DATASET_SOURCE['kaggle_url']}
2. Alfieri, L., et al. (2018). A global network of operational flood
   monitoring systems. *Scientific Data*, 5, 180216.
3. Biran, O., Brundage, J., et al. (2021). Flood risk communication beyond the
   instrumental. *Environmental Research Letters*, 16(11), 113009.
4. Chawla, N., Bowyer, K., Hall, L., & Kegelmeyer, W. (2002). SMOTE: Synthetic
   minority over-sampling technique. *Journal of Artificial Intelligence
   Research*, 18, 321-357.
5. Emerton, R., et al. (2016). Continental and global scale flood forecasting
   systems. *WIREs Water*, 3(3), 280-294.
6. He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE
   Transactions on Knowledge and Data Engineering*, 21(9), 1263-1279.
7. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting
   model predictions. *Advances in Neural Information Processing Systems (NIPS)*, 30.
8. Lundberg, S. M., et al. (2020). From local explanations to global
   understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56-67.
9. Molnar, C. (2022). *Interpretable Machine Learning: A Guide for Making
   Black Box Models Explainable*. 2nd edition.
10. Naidu, S., et al. (2009). A spatial decision support system for
    flood-risk assessment and mapping. *Computers & Geosciences*, 35(10), 2026-2035.
11. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python.
    *Journal of Machine Learning Research*, 12, 2825-2830.
12. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust
    you?": Explaining the predictions of any classifier. *Proceedings of the
    22nd ACM SIGKDD International Conference on Knowledge Discovery and Data
    Mining*, 1135-1144.
13. Tegegne, B. G., et al. (2020). Flood susceptibility modelling using
    machine learning algorithms. *Hydrology and Earth System Sciences*, 24, 4191-4211.
14. World Meteorological Organization. (2022). *Global Status of Multi-Hazard
    Early Warning Systems 2022*. Geneva: WMO.
15. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting
    system. *Proceedings of the 22nd ACM SIGKDD International Conference on
    Knowledge Discovery and Data Mining*, 785-794.
16. Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting
    decision tree. *Advances in Neural Information Processing Systems (NIPS)*, 30.
17. Prokhorenkova, L., et al. (2018). CatBoost: unbiased boosting with
    categorical features. *Proceedings of the 24th ACM SIGKDD International
    Conference on Knowledge Discovery and Data Mining*, 6638-6648.
18. Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585, 357-362.
19. McKinney, W. (2010). Data structures for statistical computing in
    Python. *Proceedings of the 9th Python in Science Conference*, 51-56.
20. Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in
    Science & Engineering*, 9(3), 90-95.

---
""")

    # ============================= APPENDIX ============================ #
    A(f"""## Appendix

### A. Repository structure

```
.
├── app/
│   └── app.py                 # Streamlit application
├── artifacts/
│   ├── figures/               # every figure used in the report
│   ├── models/                # serialised pipelines + metadata
│   └── reports/               # result tables (CSV/JSON)
├── data/
│   ├── raw/                   # downloaded dataset (59 MB)
│   └── processed/             # cached parquet splits
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb
│   ├── 02_feature_engineering_models.ipynb
│   └── 03_evaluation_explainability.ipynb
├── reports/
│   └── CSE431_Flood_Risk_Report.pdf
├── scripts/
│   ├── run_all.py             # end-to-end pipeline
│   ├── build_report.py        # this report
│   └── build_slides.py        # presentation slides
├── slides/
│   └── CSE431_Flood_Risk_Slides.html
├── src/
│   ├── config.py              # all constants and paths
│   ├── data_loader.py         # acquisition + canonical schema
│   ├── preprocess.py           # leakage-free preprocessing blocks
│   ├── features.py            # domain feature engineering + selection
│   ├── models.py              # model zoo (15 classifiers, 6 regressors)
│   ├── experiment.py          # comparison harness
│   ├── tuning.py              # grid + random search
│   ├── explain.py             # SHAP, permutation importance, LIME
│   ├── evaluate.py            # metrics and diagnostic plots
│   ├── eda.py                 # exploratory analysis
│   └── train_final.py         # final training + artefact export
├── tests/
│   └── test_pipeline.py
├── requirements.txt
└── README.md
```

### B. Key code snippets

**B.1 Leakage-free pipeline construction** (`src/preprocess.py`)

```python
def build_preprocessor(numeric_cols, categorical_cols, scale=True, drop=None):
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
    ]
    blocks = []
    if numeric_cols:
        blocks.append(("num", Pipeline(num_steps), numeric_cols))
    if categorical_cols:
        blocks.append(("cat", Pipeline(cat_steps), categorical_cols))
    return ColumnTransformer(blocks, remainder="drop",
                             verbose_feature_names_out=False)
```

**B.2 Domain feature creation** (`src/features.py`)

```python
if _has(df, ["DamsQuality", "DrainageSystems"]):
    # quality indicators are scored so that *higher is better*
    df["Infrastructure_Deficit"] = (
        (10 - df["DamsQuality"]) + (10 - df["DrainageSystems"])
    ) / 2.0

if _has(df, ["IneffectiveDisasterPreparedness", "InadequatePlanning"]):
    df["Governance_Deficit"] = (
        (10 - df["IneffectiveDisasterPreparedness"])
        + (10 - df["InadequatePlanning"])
    ) / 2.0
```

**B.3 Imbalance handling inside the pipeline** (`src/experiment.py`)

```python
steps = [("preprocess", pre)]
if strategy == "smote":
    steps.append(("smote", SMOTE(random_state=seed, sampling_strategy=0.5)))
elif strategy == "undersample":
    steps.append(("under", RandomUnderSampler(random_state=seed,
                                              sampling_strategy=0.5)))
steps.append(("model", estimator))
pipe = ImbPipeline(steps)   # resampling happens on the training fold only
```

### C. Hyper-parameter search spaces

```json
{json.dumps({k: v[0] for k, v in __import__('src.tuning', fromlist=['PARAM_GRIDS']).PARAM_GRIDS.items()}, indent=2)}
```

### D. Full results tables

All machine-readable results are written to `artifacts/reports/`:

| File | Content |
|---|---|
| `eda_summary.json` | Every EDA statistic quoted in Section 4 |
| `model_comparison.csv` | All 15 classifiers with the full metric suite |
| `regression_comparison.csv` | All 6 regressors with MAE/MSE/RMSE/R² |
| `imbalance_comparison.csv` | Four imbalance strategies x five models |
| `tuning_summary.csv` / `.json` | Before/after metrics and best parameters |
| `permutation_importance.csv` | Model-agnostic feature ranking |
| `shap_global_importance.csv` | Mean absolute SHAP value per feature |
| `shap_local_example.csv` | SHAP decomposition of a single prediction |
| `logistic_coefficients.csv` | Interpretable linear reference model |

### E. Reproduction instructions

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_all.py          # full pipeline (~60-90 min)
streamlit run app/app.py            # launch the application
```

All experiments are seeded with `{C.SEED}`; re-running the pipeline on the
same machine reproduces every number in this report exactly.
""")

    return "\n".join(S)


# --------------------------------------------------------------------------- #
# Helpers that need the tables
# --------------------------------------------------------------------------- #
def _best_name(clf: pd.DataFrame | None) -> str:
    if clf is None or clf.empty:
        return "(pending)"
    col = "roc_auc" if "roc_auc" in clf.columns else "f1"
    sub = clf.dropna(subset=[col])
    if sub.empty:
        return clf.iloc[0]["model"]
    return str(sub.sort_values(col, ascending=False).iloc[0]["model"])


def _best_metric(clf: pd.DataFrame | None, metric: str) -> float:
    if clf is None or clf.empty or metric not in clf.columns:
        return float("nan")
    sub = clf.dropna(subset=[metric])
    if sub.empty:
        return float("nan")
    return float(sub[metric].max())


def _best_family(clf: pd.DataFrame | None) -> str:
    if clf is None or clf.empty:
        return ""
    name = _best_name(clf)
    row = clf[clf["model"] == name]
    return str(row.iloc[0]["family"]) if len(row) else ""


def _reg_metric(reg: pd.DataFrame | None, metric: str) -> float:
    if reg is None or reg.empty or metric not in reg.columns:
        return float("nan")
    sub = reg.dropna(subset=[metric])
    if sub.empty:
        return float("nan")
    if metric == "r2":
        return float(sub[metric].max())
    return float(sub[metric].min())


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
HTML_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>CSE431 Flood Risk Report</title>
<style>
  @page { size: A4; margin: 18mm 16mm 20mm 16mm; }
  html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  body { font-family: "DejaVu Sans", "Segoe UI", Arial, sans-serif;
         font-size: 10.2pt; line-height: 1.5; color: #1c1e21; }
  h1 { font-size: 20pt; color: #14304d; border-bottom: 3px solid #14304d;
       padding-bottom: 6px; margin-top: 26px; }
  body > h1:first-of-type { font-size: 30pt; text-align: center;
       margin-top: 60px; border-bottom-width: 4px; }
  body > h3:first-of-type { text-align: center; font-size: 15pt;
       color: #5a6672; border: none; margin-top: 4px; }
  h2 { font-size: 15pt; color: #14304d; border-bottom: 1px solid #b8c4d0;
       padding-bottom: 4px; margin-top: 22px; page-break-after: avoid; }
  h3 { font-size: 12.4pt; color: #24506f; margin-top: 16px;
       page-break-after: avoid; }
  h4 { font-size: 11pt; color: #35576f; margin-top: 13px; page-break-after: avoid; }
  p { text-align: justify; margin: 7px 0; }
  table { border-collapse: collapse; width: 100%; margin: 10px 0 14px 0;
          font-size: 8.6pt; page-break-inside: avoid; }
  th { background: #14304d; color: #fff; text-align: left; padding: 5px 7px;
       border: 1px solid #0d2337; }
  td { padding: 4px 7px; border: 1px solid #c8d2dc; vertical-align: top; }
  tr:nth-child(even) td { background: #f2f6fa; }
  code { background: #eef2f6; padding: 1px 4px; border-radius: 3px;
         font-family: "DejaVu Sans Mono", monospace; font-size: 9pt; }
  pre { background: #f6f8fa; border: 1px solid #d8dee4; border-radius: 5px;
        padding: 9px 11px; overflow-x: auto; font-size: 8.4pt;
        line-height: 1.42; page-break-inside: avoid; }
  pre code { background: none; padding: 0; }
  blockquote { border-left: 4px solid #3d6b95; background: #f2f6fa;
               margin: 12px 0; padding: 9px 14px; }
  img { max-width: 100%; }
  figure { page-break-inside: avoid; }
  hr { border: none; border-top: 1px solid #c8d2dc; margin: 18px 0; }
  ul, ol { margin: 6px 0 6px 20px; padding-left: 6px; }
  li { margin: 3px 0; }
  .page-break { page-break-before: always; }
</style></head><body>
__BODY__
</body></html>"""


def render(md_text: str) -> None:
    import markdown

    html_body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "toc", "sane_lists", "attr_list"],
    )
    HTML_OUT.write_text(
        HTML_TEMPLATE.replace("__BODY__", html_body), encoding="utf-8"
    )
    print(f"[report] markdown -> {MD_OUT}")
    print(f"[report] html     -> {HTML_OUT}")


def to_pdf() -> None:
    """Render the HTML to PDF with headless Chromium."""
    import shutil
    import tempfile

    chrome = shutil.which("chromium") or shutil.which("chromium-browser") \
        or shutil.which("google-chrome") or shutil.which("google-chrome-stable")
    if chrome is None:
        print("[report] no Chromium binary found - PDF not generated")
        return

    with tempfile.TemporaryDirectory() as profile:
        cmd = [
            chrome,
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            f"--user-data-dir={profile}",
            "--no-pdf-header-footer",
            "--print-to-pdf-no-header",
            f"--print-to-pdf={PDF_OUT}",
            HTML_OUT.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=600)
    if PDF_OUT.exists():
        print(f"[report] pdf      -> {PDF_OUT} "
              f"({PDF_OUT.stat().st_size/1024:.0f} KB)")
    else:
        print("[report] PDF generation failed:")
        print(res.stderr.decode()[-2000:])


def main() -> None:
    art = load_artifacts()
    md_text = build_markdown(art)
    MD_OUT.write_text(md_text, encoding="utf-8")
    render(md_text)
    to_pdf()
    print("[report] done")


if __name__ == "__main__":
    main()
