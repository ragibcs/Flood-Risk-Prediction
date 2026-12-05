"""
CSE431 - Flood Risk Prediction & Early-Warning System
======================================================

Streamlit front-end for the project.  Users enter the 20 published risk
indicators for a region-month, and the application returns

  * the predicted **flood probability** (regression model),
  * the probability of a **high-risk flood event** (classification model),
  * a traffic-light risk level and the recommended preparedness actions,
  * a local SHAP explanation of *why* the model produced that verdict.

Run with::

    streamlit run app/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src import config as C  # noqa: E402
from src import features as FE  # noqa: E402

st.set_page_config(
    page_title=C.STREAMLIT_TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------- #
# Caching / loading
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading trained models ...")
def load_artifacts():
    import joblib

    meta = json.loads(C.METADATA_FILE.read_text())
    clf = joblib.load(C.CLASSIFIER_FILE)
    reg = joblib.load(C.REGRESSOR_FILE) if C.REGRESSOR_FILE.exists() else None
    return meta, clf, reg


meta, clf, reg = load_artifacts()

FEATURE_GROUPS: dict[str, list[str]] = {
    "Climate & Environment": [
        "MonsoonIntensity", "ClimateChange", "Deforestation", "Siltation",
        "Landslides", "CoastalVulnerability", "Watersheds",
    ],
    "Infrastructure & Management": [
        "TopographyDrainage", "RiverManagement", "DamsQuality",
        "DrainageSystems", "DeterioratingInfrastructure",
    ],
    "Human Pressure": [
        "Urbanization", "PopulationScore", "Encroachments",
        "AgriculturalPractices", "WetlandLoss",
    ],
    "Governance & Preparedness": [
        "IneffectiveDisasterPreparedness", "InadequatePlanning",
        "PoliticalFactors",
    ],
}

RISK_BANDS = [
    (0.45, "Low", "#2E7D32",
     "Routine monitoring. No external warning required."),
    (0.52, "Moderate", "#F9A825",
     "Alert the district administration; verify drainage and reservoir levels."),
    (0.56, "High", "#EF6C00",
     "Issue a pre-emptive warning, pre-position rescue teams, open relief camps."),
    (1.01, "Severe", "#C62828",
     "Full-scale evacuation readiness, continuous monitoring, force deployment "
     "of rescue and relief assets."),
]

FEATURE_HELP: dict[str, str] = {
    "MonsoonIntensity": "Severity of the monsoon season (0 = mild, 20 = extreme)",
    "TopographyDrainage": "How well the terrain drains water (0 = poor, 20 = excellent)",
    "RiverManagement": "Quality of river management practice (0 = poor, 20 = excellent)",
    "Deforestation": "Extent of deforestation (0 = none, 20 = severe)",
    "Urbanization": "Degree of urbanisation (0 = rural, 20 = fully urban)",
    "ClimateChange": "Severity of climate change impact (0 = mild, 20 = severe)",
    "DamsQuality": "Structural quality of dams (0 = dilapidated, 20 = excellent)",
    "Siltation": "River-bed siltation (0 = clean, 20 = heavily silted)",
    "AgriculturalPractices": "Intensity of flood-prone farming (0 = mild, 20 = severe)",
    "Encroachments": "Encroachment on flood plains and waterways (0 = none, 20 = severe)",
    "IneffectiveDisasterPreparedness": "Ineffectiveness of preparedness plans",
    "DrainageSystems": "Condition of urban drainage systems (0 = failed, 20 = excellent)",
    "CoastalVulnerability": "Exposure of the coast to storm surge",
    "Landslides": "Landslide susceptibility of the terrain",
    "Watersheds": "Condition of upstream watersheds (0 = degraded, 20 = pristine)",
    "DeterioratingInfrastructure": "Deterioration of roads, bridges and embankments",
    "PopulationScore": "Population density pressure (0 = sparse, 20 = extreme)",
    "WetlandLoss": "Loss of natural wetland buffering capacity",
    "InadequatePlanning": "Adequacy of flood contingency planning (0 = none, 20 = adequate)",
    "PoliticalFactors": "Degree of political interference in flood management",
}

ACTION_TABLE = {
    "Low": [
        "Keep the routine monitoring and awareness campaign running.",
        "No evacuation or pre-positioning required.",
    ],
    "Moderate": [
        "Alert the district disaster-management officer.",
        "Verify the drainage network and reservoir release schedule.",
        "Refresh the public advisory through radio and SMS.",
    ],
    "High": [
        "Issue a pre-emptive public warning through all media channels.",
        "Pre-position rescue teams, boats and relief material at staging points.",
        "Open relief camps and confirm evacuation routes.",
    ],
    "Severe": [
        "Order a phased evacuation of low-lying settlements.",
        "Deploy the full rescue and relief force and continuous river monitoring.",
        "Activate the district's worst-case flood contingency plan.",
    ],
}


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.title("Flood Risk System")
    st.caption("CSE431 – Machine Learning | End-to-End Application")

    clf_meta = meta["classifier"]
    st.markdown("---")
    st.markdown("### Model card")
    st.markdown(
        f"""
- **Alerting model:** {clf_meta['model_name']} ({clf_meta['family']})
- **Imbalance handling:** {clf_meta['strategy'].replace('_', ' ')}
- **Training rows:** {clf_meta['n_train']:,}
- **Test ROC-AUC:** {clf_meta['metrics'].get('roc_auc', float('nan')):.4f}
- **Test F1:** {clf_meta['metrics'].get('f1', float('nan')):.4f}
- **Recall:** {clf_meta['metrics'].get('recall', float('nan')):.4f}
"""
    )
    if meta.get("regressor"):
        rm = meta["regressor"]["metrics"]
        st.markdown(
            f"""
**Probability model:** {meta['regressor']['model_name']}
- R²: {rm.get('r2', float('nan')):.4f}
- RMSE: {rm.get('rmse', float('nan')):.4f}
"""
        )
    st.markdown("---")
    st.caption(
        f"Dataset: {meta['dataset']['title']} — {meta['dataset']['kaggle_url']}"
    )


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("Flood Risk Prediction & Early-Warning System")
st.markdown(
    """
Enter the socio-environmental profile of a region for the reporting period and
the system returns the **predicted flood probability**, the
**probability of a high-risk flood event**, an interpretable risk level and the
recommended preparedness actions.
"""
)

threshold = st.sidebar.slider(
    "High-risk decision threshold",
    min_value=0.40, max_value=0.65, value=float(meta["risk_threshold"]),
    step=0.01,
    help="A record is flagged as a high-risk flood event when the predicted "
         "probability reaches this level. The default 0.55 reproduces the "
         "label definition used during training.",
)
st.sidebar.markdown(
    f"*Current threshold:* **0.55 → {threshold:.2f}** "
    f"({int((threshold - 0.55) * 1000):+d} thousandths from the training label)"
)

tab_predict, tab_explain, tab_perf, tab_about = st.tabs(
    ["Predict", "Explain the model", "Model performance", "About"]
)


# --------------------------------------------------------------------------- #
# Tab 1 - Prediction
# --------------------------------------------------------------------------- #
with tab_predict:
    st.subheader("Region profile")
    st.caption("Move the sliders to describe the region. All 20 indicators are "
               "scored 0–20 exactly as in the source dataset.")

    defaults = {r["feature"]: r["median"] for r in meta["feature_reference"]}
    inputs: dict[str, float] = {}

    cols = st.columns(2)
    for gi, (group, feats) in enumerate(FEATURE_GROUPS.items()):
        with cols[gi % 2]:
            with st.container(border=True):
                st.markdown(f"**{group}**")
                for f in feats:
                    lo = 0
                    hi = 20
                    inputs[f] = st.slider(
                        f, min_value=lo, max_value=hi,
                        value=int(round(float(np.clip(defaults.get(f, 5), lo, hi)))),
                        step=1, help=FEATURE_HELP.get(f, ""),
                        key=f"in_{f}",
                    )

    st.markdown("---")
    c1, c2, c3 = st.columns([1, 1, 2])
    predict_clicked = c1.button("Predict flood risk", type="primary", width="stretch")
    reset_clicked = c2.button("Reset to medians", width="stretch")
    c3.caption(
        "The predictor applies the same domain-based feature engineering and the "
        "same preprocessing pipeline that were fitted during training."
    )

    if reset_clicked:
        for f in defaults:
            st.session_state.pop(f"in_{f}", None)
        st.rerun()

    if predict_clicked:
        raw = pd.DataFrame([inputs])
        engineered = FE.create_features(raw)
        feat_cols = clf_meta["features"]
        X = engineered[feat_cols]

        p_high = float(clf.predict_proba(X)[0, 1])
        p_prob = float(reg.predict(X)[0]) if reg is not None else float("nan")

        band = next((b for b in RISK_BANDS if p_high < b[0]), RISK_BANDS[-1])
        level, colour, advice = band[1], band[2], band[3]

        st.markdown("---")
        st.subheader("Prediction result")

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted flood probability", f"{p_prob:.4f}")
        m2.metric("P(high-risk flood event)", f"{p_high:.2%}")
        m3.metric("Decision", "ALERT" if p_high >= threshold else "NO ALERT")

        st.markdown(
            f"<div style='padding:14px 18px;border-radius:10px;background:{colour}22;"
            f"border-left:8px solid {colour}'>"
            f"<div style='font-size:26px;font-weight:700;color:{colour}'>{level}</div>"
            f"<div style='font-size:15px'>{advice}</div>"
            f"<div style='font-size:13px;opacity:.8'>Probability of a high-risk "
            f"event = {p_high:.2%} (threshold {threshold:.2f})</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown("### Recommended preparedness actions")
        for action in ACTION_TABLE[level]:
            st.markdown(f"- {action}")

        with st.expander("Show the exact values sent to the model"):
            st.dataframe(
                engineered.T.rename(columns={0: "value"}),
                height=520,
            )


# --------------------------------------------------------------------------- #
# Tab 2 - Explanation
# --------------------------------------------------------------------------- #
with tab_explain:
    st.subheader("What drives the prediction?")
    st.markdown(
        """
The figures below are produced with **SHAP** (Shapley Additive Explanations)
and **permutation importance**.  SHAP decomposes an individual prediction into
the contribution of every feature relative to the dataset average, which is
what makes a tree ensemble auditable for a disaster-management decision.
"""
    )

    imp_path = C.REPORTS_DIR / "permutation_importance.csv"
    if imp_path.exists():
        imp = pd.read_csv(imp_path)
        st.markdown("#### Global feature importance (permutation importance)")
        st.dataframe(imp.head(15), height=420)
        st.image(str(C.FIGURES_DIR / "shap_global_importance.png"), width="stretch")
    else:
        st.info("Run `python scripts/run_all.py` to generate the explanation "
                "artefacts.")

    shap_fig = C.FIGURES_DIR / "shap_beeswarm.png"
    if shap_fig.exists():
        st.markdown("#### SHAP beeswarm (global attribution)")
        st.image(str(shap_fig), width="stretch")


# --------------------------------------------------------------------------- #
# Tab 3 - Performance
# --------------------------------------------------------------------------- #
with tab_perf:
    st.subheader("Model performance on the held-out test split")
    m = clf_meta["metrics"]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Accuracy", f"{m.get('accuracy', float('nan')):.4f}")
    k2.metric("Precision", f"{m.get('precision', float('nan')):.4f}")
    k3.metric("Recall", f"{m.get('recall', float('nan')):.4f}")
    k4.metric("F1-score", f"{m.get('f1', float('nan')):.4f}")
    k5.metric("ROC-AUC", f"{m.get('roc_auc', float('nan')):.4f}")

    cm_path = C.FIGURES_DIR / "final_confusion_matrix.png"
    if cm_path.exists():
        st.image(str(cm_path), caption="Confusion matrix of the final model",
                 width=460)

    sweep_path = C.REPORTS_DIR / "model_comparison.csv"
    if sweep_path.exists():
        st.markdown("#### Full model comparison")
        df = pd.read_csv(sweep_path)
        cols = [c for c in ["model", "family", "accuracy", "precision", "recall",
                            "f1", "roc_auc", "train_seconds"]
                if c in df.columns]
        st.dataframe(df[cols].sort_values(
            "roc_auc" if "roc_auc" in df.columns else "f1",
            ascending=False), height=460)


# --------------------------------------------------------------------------- #
# Tab 4 - About
# --------------------------------------------------------------------------- #
with tab_about:
    st.markdown(
        f"""
### {meta['project']}

**Course:** {meta['course']}

#### Problem
Flood risk is decided by a chain of interacting socio-environmental factors:
monsoon intensity, catchment deforestation, drainage quality, governance and
population pressure.  Early-warning systems need a *quantitative* estimate of
how likely a flood event is, and an explanation that a district officer can
act on.  This project builds exactly that: a calibrated probability model plus
a binary alerting model, both fully explainable.

#### Dataset
| Property | Value |
|---|---|
| Title | {meta['dataset']['title']} |
| Source | {meta['dataset']['kaggle_url']} |
| Rows | {clf_meta['n_train'] + clf_meta['n_test']:,} |
| Raw features | {len(meta['raw_features'])} |
| Engineered features | {len(meta['engineered_features'])} |
| Target | `{meta['target_regression']}` (regression) and `{meta['target']}` (classification, threshold {meta['risk_threshold']}) |

#### Pipeline
1. **EDA** - distributions, class balance, outliers, correlation, PCA, drift check.
2. **Preprocessing** - leakage-free `Pipeline` (impute → encode → scale).
3. **Feature engineering** - 8 domain-based features (deficits, stress indices,
   interactions) plus correlation screening and RFE.
4. **Imbalance handling** - class weights, SMOTE and random under-sampling
   compared head to head.
5. **Model development** - 15 classifiers from 8 families + 6 regressors.
6. **Tuning** - randomised and grid search on 5 models.
7. **Explainability** - SHAP, permutation importance and LIME.
8. **Deployment** - this Streamlit application.
"""
    )
