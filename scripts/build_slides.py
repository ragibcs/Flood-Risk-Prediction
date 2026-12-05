#!/usr/bin/env python
"""
Build the presentation slides as a self-contained HTML deck (+ PDF export).

    python scripts/build_slides.py
"""
from __future__ import annotations

import json
import subprocess
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402

SLIDES_DIR = ROOT / "slides"
SLIDES_DIR.mkdir(parents=True, exist_ok=True)
HTML_OUT = SLIDES_DIR / "CSE431_Flood_Risk_Slides.html"
PDF_OUT = SLIDES_DIR / "CSE431_Flood_Risk_Slides.pdf"

PROJECT_TITLE = "Flood Risk Prediction and Early-Warning System"
COURSE = "CSE431 – Machine Learning"


def _read_json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def _read_csv(p: Path):
    return pd.read_csv(p) if p.exists() else None


def _best(clf, metric="roc_auc"):
    if clf is None or clf.empty or metric not in clf.columns:
        return None, float("nan")
    sub = clf.dropna(subset=[metric])
    if sub.empty:
        return None, float("nan")
    row = sub.sort_values(metric, ascending=False).iloc[0]
    return row, float(row[metric])


def build() -> str:
    eda = _read_json(C.REPORTS_DIR / "eda_summary.json")
    clf = _read_csv(C.REPORTS_DIR / "model_comparison.csv")
    reg = _read_csv(C.REPORTS_DIR / "regression_comparison.csv")
    meta = _read_json(C.METADATA_FILE)

    winner, auc = _best(clf)
    wname = winner["model"] if winner is not None else "—"
    wfam = winner["family"] if winner is not None else ""
    wf1 = float(winner["f1"]) if winner is not None and "f1" in clf.columns else float("nan")
    wrec = float(winner["recall"]) if winner is not None and "recall" in clf.columns else float("nan")
    wprec = float(winner["precision"]) if winner is not None and "precision" in clf.columns else float("nan")

    reg_r2 = float("nan")
    if reg is not None and "r2" in reg.columns:
        reg_r2 = float(reg["r2"].dropna().max())

    def fig(name: str, h: int = 360) -> str:
        p = (ROOT / "artifacts" / "figures" / name)
        if not p.exists():
            return ""
        return (f'<img class="shot" src="../artifacts/figures/{name}" '
                f'style="max-height:{h}px">')

    def top_models(n=6) -> str:
        if clf is None or "roc_auc" not in clf.columns:
            return "<tr><td colspan='4'>results pending</td></tr>"
        sub = clf.dropna(subset=["roc_auc"]).sort_values("roc_auc", ascending=False).head(n)
        rows = ""
        for _, r in sub.iterrows():
            rows += (f"<tr><td>{r['model']}</td><td class='l'>{r['family']}</td>"
                     f"<td>{r['roc_auc']:.4f}</td><td>{r['f1']:.4f}</td>"
                     f"<td>{r['recall']:.4f}</td></tr>")
        return rows

    S: list[str] = []
    A = S.append

    A(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>CSE431 – Flood Risk Prediction and Early-Warning System</title>
<style>
  :root {{ --navy:#14304d; --blue:#24506f; --red:#c44e52; --green:#2e7d32;
           --bg:#fbfbfd; --fg:#1c1e21; --muted:#5a6672; }}
  * {{ box-sizing:border-box; }}
  @page {{ size: 1280px 720px; margin: 0; }}
  @media print {{
    html, body {{ width:1280px; }}
    .slide {{ margin:0; box-shadow:none; width:1280px; height:720px;
              page-break-after:always; break-after:page; }}
    .slide:last-child {{ page-break-after:auto; break-after:auto; }}
  }}
  body {{ margin:0; background:#2b3138; font-family:"DejaVu Sans",Arial,sans-serif;
         color:var(--fg); }}
  .deck {{ width:100%; }}
  .slide {{ width:1280px; height:720px; margin:22px auto; background:var(--bg);
            position:relative; padding:46px 62px; box-shadow:0 8px 30px rgba(0,0,0,.45);
            display:flex; flex-direction:column; overflow:hidden;
            page-break-after:always; }}
  .slide h1 {{ font-size:44px; color:var(--navy); margin:0 0 14px; line-height:1.15; }}
  .slide h2 {{ font-size:33px; color:var(--navy); margin:0 0 20px;
               border-bottom:3px solid var(--navy); padding-bottom:10px; }}
  .slide h3 {{ font-size:21px; color:var(--blue); margin:16px 0 8px; }}
  p, li {{ font-size:19px; line-height:1.5; }}
  ul {{ margin:8px 0; padding-left:26px; }}
  .lead {{ font-size:22px; color:var(--muted); }}
  .foot {{ position:absolute; bottom:18px; left:62px; right:62px; display:flex;
           justify-content:space-between; font-size:13px; color:var(--muted);
           border-top:1px solid #d8dbe0; padding-top:8px; }}
  .num {{ font-weight:bold; color:var(--navy); }}
  .cols {{ display:flex; gap:28px; flex:1; min-height:0; }}
  .col {{ flex:1; min-width:0; }}
  table {{ border-collapse:collapse; width:100%; font-size:16px; margin:10px 0; }}
  th {{ background:var(--navy); color:#fff; padding:7px 9px; text-align:left; }}
  td {{ padding:6px 9px; border:1px solid #c8d2dc; }}
  tr:nth-child(even) td {{ background:#eef3f8; }}
  td.l {{ color:var(--muted); }}
  .kpis {{ display:flex; gap:16px; margin:16px 0; }}
  .kpi {{ flex:1; background:#fff; border:1px solid #d8dbe0; border-radius:9px;
          padding:13px 15px; border-top:4px solid var(--blue); }}
  .kpi .v {{ font-size:29px; font-weight:bold; color:var(--navy); }}
  .kpi .l {{ font-size:13px; color:var(--muted); text-transform:uppercase;
             letter-spacing:.4px; }}
  .shot {{ max-width:100%; max-height:360px; border:1px solid #d8dbe0;
           border-radius:6px; margin:6px 0; display:block; }}
  .two {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
  .tag {{ display:inline-block; background:var(--navy); color:#fff; border-radius:14px;
          padding:3px 12px; font-size:14px; margin-right:6px; }}
  .accent {{ color:var(--red); font-weight:bold; }}
  .good {{ color:var(--green); font-weight:bold; }}
  .title-slide {{ background:linear-gradient(135deg,#14304d,#2c5878); color:#fff;
                  justify-content:center; }}
  .title-slide h1 {{ color:#fff; font-size:54px; }}
  .title-slide p {{ color:#cfe0ee; }}
  @media print {{
    body {{ background:#fff; }}
    .slide {{ margin:0; box-shadow:none; width:1280px; height:720px; }}
  }}
</style></head><body><div class="deck">

<!-- 1 TITLE -->
<div class="slide title-slide">
  <h1>🌊 {PROJECT_TITLE}</h1>
  <p style="font-size:25px;margin-bottom:34px">
     Quantifying flood probability and triggering district-level early warnings<br>
     with explainable machine learning</p>
  <p style="font-size:18px">
     <b>{COURSE}</b><br>
     Dataset: {C.DATASET_SOURCE['title']}<br>
     {eda.get('shape',[0,0])[0]:,} records · 20 risk indicators · 15 classifiers · 8 families</p>
  <div class="foot"><span>{COURSE}</span><span>1</span></div>
</div>

<!-- 2 PROBLEM -->
<div class="slide">
  <h2>1 · The Problem</h2>
  <div class="cols">
    <div class="col">
      <h3>Why flood risk?</h3>
      <ul>
        <li>Floods are the <b>most frequent and most damaging</b> natural disaster.</li>
        <li>Risk is <b>multi-causal</b>: monsoon, deforestation, drainage,
            population pressure and governance act <b>together</b>.</li>
        <li>Every signal alone is weak (|r| &le; 0.19) — but combined they are
            decisive.</li>
        <li>The decision is <b>asymmetric</b>: a missed warning costs lives;
            an unnecessary one costs money.</li>
      </ul>
    </div>
    <div class="col">
      <h3>Problem statement</h3>
      <div class="tag">Regression</div><div class="tag">Classification</div>
      <div class="tag">Explainability</div><div class="tag">Deployment</div>
      <p style="margin-top:14px">Given 20 socio-environmental indicators,
      estimate the <b>probability</b> that a region suffers a high-risk flood
      event and <b>justify</b> that estimate in terms a district officer can
      act on.</p>
      <div class="kpis">
        <div class="kpi"><div class="l">Records</div><div class="v">{eda.get('shape',[0,0])[0]/1e6:.2f}M</div></div>
        <div class="kpi"><div class="l">Indicators</div><div class="v">20</div></div>
        <div class="kpi"><div class="l">Positive rate</div><div class="v">{eda.get('positive_rate',0)*100:.1f}%</div></div>
      </div>
    </div>
  </div>
  <div class="foot"><span>{PROJECT_TITLE}</span><span>2</span></div>
</div>

<!-- 3 DATA -->
<div class="slide">
  <h2>2 · Dataset</h2>
  <div class="cols">
    <div class="col">
      <table>
        <tr><th>Property</th><th>Value</th></tr>
        <tr><td>Source</td><td>Kaggle Playground Series S4E5</td></tr>
        <tr><td>Rows</td><td>{eda.get('shape',[0,0])[0]:,}</td></tr>
        <tr><td>Columns</td><td>{eda.get('shape',[0,0])[1]}</td></tr>
        <tr><td>Missing values</td><td class="good">{eda.get('missing_total',0):,}</td></tr>
        <tr><td>Duplicate rows</td><td class="good">{eda.get('duplicate_rows',0):,}</td></tr>
        <tr><td>Imbalance</td><td>{eda.get('imbalance_ratio',0):.2f} : 1</td></tr>
        <tr><td>Target (regression)</td><td><code>FloodProbability</code></td></tr>
        <tr><td>Target (classification)</td><td><code>HighFloodRisk</code> (≥ {C.RISK_THRESHOLD})</td></tr>
      </table>
    </div>
    <div class="col">
      {fig('eda_01_target_distribution.png', 235)}
      {fig('eda_02_class_distribution.png', 235)}
    </div>
  </div>
  <div class="foot"><span>{PROJECT_TITLE}</span><span>3</span></div>
</div>

<!-- 4 EDA -->
<div class="slide">
  <h2>3 · Exploratory Analysis</h2>
  <div class="cols">
    <div class="col">
      <ul>
        <li><b>Clean file</b> — zero missing cells, zero duplicates.</li>
        <li><b>No target drift</b> in record order
            (r = {eda.get('corr_id_target',0):+.5f}) → a random stratified split is valid.</li>
        <li><b>Raw indicators are near-independent</b> and each correlates only
            weakly with the target.</li>
        <li><b>Outliers are legitimate extremes</b> (bounded 0–20 ordinal
            scores) → winsorise, never delete.</li>
      </ul>
      <h3>What the EDA told us to do</h3>
      <p class="lead">The signal is in the <b>combination</b> of indicators, so
      the model must aggregate them — and the imbalance must be handled
      explicitly, because accuracy alone would score 0.80 for a model that
      never raises an alarm.</p>
    </div>
    <div class="col">
      {fig('eda_08_target_correlation.png', 400)}
    </div>
  </div>
  <div class="foot"><span>{PROJECT_TITLE}</span><span>4</span></div>
</div>

<!-- 5 FEATURES -->
<div class="slide">
  <h2>4 · Feature Engineering</h2>
  <div class="cols">
    <div class="col">
      <p class="lead">Eight <b>domain-based</b> aggregates that capture how
      vulnerabilities combine.</p>
      <table>
        <tr><th>Feature</th><th>Meaning</th></tr>
        <tr><td><code>Infrastructure_Deficit</code></td><td>Mean shortfall in dams &amp; drainage</td></tr>
        <tr><td><code>Governance_Deficit</code></td><td>Mean shortfall in preparedness &amp; planning</td></tr>
        <tr><td><code>Environmental_Stress</code></td><td>Monsoon + climate + deforestation</td></tr>
        <tr><td><code>Urban_Pressure</code></td><td>Urbanisation + population + encroachment</td></tr>
        <tr><td><code>Expert_Risk_Score</code></td><td>Mean of all 20 indicators</td></tr>
        <tr><td><code>Risk_Spread</code></td><td>Dispersion across indicators</td></tr>
        <tr><td><code>Infrastructure_Governance_Interaction</code></td><td>Compounding effect</td></tr>
        <tr><td><code>Catchment_Resilience</code></td><td>System-level resilience</td></tr>
      </table>
    </div>
    <div class="col">
      {fig('eda_13_engineered_features.png', 330)}
      <p class="lead" style="font-size:17px"><b class="accent">Key result:</b>
      engineered features correlate with the target up to
      <b>{max(abs(v) for v in eda.get('engineered_correlations',{}).values()) if eda.get('engineered_correlations') else 0:.2f}</b> —
      up to 5× the best raw indicator.</p>
    </div>
  </div>
  <div class="foot"><span>{PROJECT_TITLE}</span><span>5</span></div>
</div>

<!-- 6 PREPROCESSING -->
<div class="slide">
  <h2>5 · Preprocessing &amp; Imbalance</h2>
  <div class="cols">
    <div class="col">
      <h3>Leakage-free by construction</h3>
      <p class="lead">All preprocessing lives <b>inside</b> the Pipeline, so it
      is re-fitted on the training fold of <i>every</i> CV split and
      hyper-parameter search.</p>
      <table>
        <tr><th>Step</th><th>Method</th></tr>
        <tr><td>Missing values</td><td>Median (numeric) / mode (categorical)</td></tr>
        <tr><td>Duplicates</td><td>None present — helper implemented anyway</td></tr>
        <tr><td>Outliers</td><td>Winsorise at 0.5 % / 99.5 %</td></tr>
        <tr><td>Encoding</td><td>OneHot (handle_unknown="ignore")</td></tr>
        <tr><td>Scaling</td><td>StandardScaler — <b>only</b> for scale-sensitive models</td></tr>
        <tr><td>Split</td><td>Stratified 80/20, seed {C.SEED}</td></tr>
      </table>
    </div>
    <div class="col">
      <h3>Four imbalance treatments compared</h3>
      <table>
        <tr><th>Strategy</th><th>Mechanism</th></tr>
        <tr><td>none</td><td>reference</td></tr>
        <tr><td>class_weight</td><td>inverse-frequency weights</td></tr>
        <tr><td>smote</td><td>synthetic minority oversampling</td></tr>
        <tr><td>undersample</td><td>random majority under-sampling</td></tr>
      </table>
      {fig('imbalance_strategies.png', 250)}
    </div>
  </div>
  <div class="foot"><span>{PROJECT_TITLE}</span><span>6</span></div>
</div>

<!-- 7 MODELS -->
<div class="slide">
  <h2>6 · Model Development — 8 families</h2>
  <table>
    <tr><th>Family</th><th>Models</th></tr>
    <tr><td>Linear</td><td>Logistic Regression</td></tr>
    <tr><td>Distance-based</td><td>k-Nearest Neighbors (k=25, distance-weighted)</td></tr>
    <tr><td>Tree-based</td><td>Decision Tree · Random Forest · Extra Trees</td></tr>
    <tr><td>Boosting</td><td>AdaBoost · Gradient Boosting · XGBoost · LightGBM · CatBoost</td></tr>
    <tr><td>Kernel-based</td><td>Support Vector Machine (RBF)</td></tr>
    <tr><td>Probabilistic</td><td>Gaussian Naive Bayes</td></tr>
    <tr><td>Neural network</td><td>Multi-Layer Perceptron (128, 64, 32) + early stopping</td></tr>
    <tr><td>Advanced ensemble</td><td>Soft Voting Classifier · Stacking Classifier</td></tr>
  </table>
  <div class="kpis">
    <div class="kpi"><div class="l">Classifiers</div><div class="v">15</div></div>
    <div class="kpi"><div class="l">Families</div><div class="v">8</div></div>
    <div class="kpi"><div class="l">Regressors</div><div class="v">6</div></div>
    <div class="kpi"><div class="l">Baseline acc.</div><div class="v">0.8013</div></div>
  </div>
  <div class="foot"><span>{PROJECT_TITLE}</span><span>7</span></div>
</div>

<!-- 8 RESULTS -->
<div class="slide">
  <h2>7 · Results</h2>
  <div class="cols">
    <div class="col" style="flex:1.15">
      <table>
        <tr><th>Model</th><th>Family</th><th>ROC-AUC</th><th>F1</th><th>Recall</th></tr>
        {top_models(7)}
      </table>
      <p class="lead" style="font-size:17px;margin-top:8px">All top models sit
      in a narrow band — the ceiling is set by the data, not by the algorithm.</p>
    </div>
    <div class="col">
      {fig('model_comparison_rocauc.png', 400)}
    </div>
  </div>
  <div class="foot"><span>{PROJECT_TITLE}</span><span>8</span></div>
</div>

<!-- 9 WINNER -->
<div class="slide">
  <h2>8 · The Winning Model</h2>
  <div class="kpis">
    <div class="kpi"><div class="l">ROC-AUC</div><div class="v">{auc:.4f}</div></div>
    <div class="kpi"><div class="l">F1</div><div class="v">{wf1:.4f}</div></div>
    <div class="kpi"><div class="l">Recall</div><div class="v">{wrec:.4f}</div></div>
    <div class="kpi"><div class="l">Precision</div><div class="v">{wprec:.4f}</div></div>
    <div class="kpi"><div class="l">R² (regressor)</div><div class="v">{reg_r2:.4f}</div></div>
  </div>
  <div class="cols">
    <div class="col">
      <h3>{wname} ({wfam})</h3>
      <ul>
        <li>Flood risk is <b>additive</b> — boosted trees sum many small
            non-linear contributions, matching the physics.</li>
        <li>Aggregated engineered features give the trees informative splits.</li>
        <li>Recall-first operating point matches the asymmetric cost of a
            missed warning.</li>
      </ul>
      {fig('final_confusion_matrix.png', 320)}
    </div>
    <div class="col">
      {fig('roc_curves.png', 430)}
    </div>
  </div>
  <div class="foot"><span>{PROJECT_TITLE}</span><span>9</span></div>
</div>

<!-- 10 TUNING -->
<div class="slide">
  <h2>9 · Hyper-parameter Tuning</h2>
  <div class="cols">
    <div class="col">
      <ul>
        <li><b>Grid Search</b> for small discrete spaces (logistic regression, SVM)</li>
        <li><b>Random Search</b> (30 draws) for boosting &amp; MLP spaces</li>
        <li><b>Stratified {C.GRID_SEARCH_CV}-fold CV</b>, scored on ROC-AUC</li>
        <li>Pipeline re-fitted inside every fold → no leakage</li>
        <li>Five models tuned; before/after reported side by side</li>
      </ul>
    </div>
    <div class="col">
      {fig('tuning_before_after.png', 400)}
    </div>
  </div>
  <div class="foot"><span>{PROJECT_TITLE}</span><span>10</span></div>
</div>

<!-- 11 XAI -->
<div class="slide">
  <h2>10 · Explainability (SHAP)</h2>
  <div class="cols">
    <div class="col">
      {fig('shap_beeswarm.png', 430)}
    </div>
    <div class="col">
      <h3>Findings</h3>
      <ul>
        <li><b>Aggregates dominate</b> the ranking — no single raw indicator
            comes close.</li>
        <li><b>Signs are physically correct</b>: monsoon, deforestation,
            urbanisation and siltation push risk up; dams, drainage,
            topography and watershed quality push it down.</li>
        <li><b>Governance is first-class</b>: preparedness and planning are
            among the most influential inputs — a policy finding.</li>
        <li>Cross-checked with <b>permutation importance</b> and
            <b>LIME</b>, plus logistic coefficients as a transparent reference.</li>
      </ul>
    </div>
  </div>
  <div class="foot"><span>{PROJECT_TITLE}</span><span>11</span></div>
</div>

<!-- 12 APP -->
<div class="slide">
  <h2>11 · The Application</h2>
  <div class="cols">
    <div class="col">
      <h3>What the user gets</h3>
      <ul>
        <li>20 grouped sliders (climate, infrastructure, human pressure, governance)</li>
        <li>Predicted <b>flood probability</b> + <b>P(high-risk event)</b></li>
        <li>Four-level risk band (Low / Moderate / High / Severe)</li>
        <li>Ordered <b>preparedness action ladder</b></li>
        <li>Adjustable alert threshold at run time</li>
        <li>SHAP explanation and global importance panels</li>
      </ul>
      <p class="lead">Built with Streamlit · serialised scikit-learn
      pipelines · model card in the sidebar.</p>
    </div>
    <div class="col">
      <div style="border:1px solid #d8dbe0;border-radius:8px;overflow:hidden;background:#fff">
        <div style="background:#14304d;color:#fff;padding:9px 14px;font-size:15px">
          🌊 Flood Risk Prediction &amp; Early-Warning System</div>
        <div style="padding:14px 16px;font-size:14px;color:#1c1e21">
          <b>Region profile</b><br>
          <span style="color:#5a6672">Climate &amp; Environment</span><br>
          MonsoonIntensity &nbsp; ▬▬●▬▬▬▬▬&nbsp; 5<br>
          Deforestation &nbsp; ▬●▬▬▬▬▬▬&nbsp; 8<br>
          <span style="color:#5a6672">Infrastructure &amp; Management</span><br>
          DamsQuality &nbsp; ▬▬▬▬●▬▬▬▬&nbsp; 4<br>
          <hr style="border:none;border-top:1px solid #d8dbe0">
          <b style="font-size:19px;color:#ef6c00">🟠 High</b><br>
          P(high-risk event) = <b>58.4 %</b> → <b>ALERT</b><br>
          <span style="color:#5a6672;font-size:13px">Issue a pre-emptive public warning;
          pre-position NDRF teams; open relief camps.</span>
        </div>
      </div>
    </div>
  </div>
  <div class="foot"><span>{PROJECT_TITLE}</span><span>12</span></div>
</div>

<!-- 13 LIMITATIONS -->
<div class="slide">
  <h2>12 · Limitations &amp; Ethics</h2>
  <div class="cols">
    <div class="col">
      <h3>Limitations</h3>
      <ul>
        <li>The Kaggle Playground file is <b>synthetic</b> — absolute metrics
            reflect the generator as much as the model.</li>
        <li><b>No temporal or spatial dimension</b> — predicts likelihood, not
            timing or location.</li>
        <li><b>Predictive, not causal</b> — no counterfactual claims.</li>
        <li>Ordinal features modelled as continuous.</li>
        <li>Single seed; no error bars on the comparison table.</li>
      </ul>
    </div>
    <div class="col">
      <h3>Ethical considerations</h3>
      <ul>
        <li>The model allocates <b>scarce relief resources</b>; a systematically
            biased model would allocate protection unevenly.</li>
        <li>False alarms at scale <b>destroy trust</b> in the warning system.</li>
        <li>Deployment requires validation against locally held-out historical
            events.</li>
        <li>Framed as <b>decision support</b>, never as an autonomous
            decision maker.</li>
      </ul>
      <h3>Future work</h3>
      <p class="lead">Real observational data · spatial &amp; temporal
      extension · uncertainty quantification · explicit cost matrices ·
      causal analysis · drift monitoring · fairness audit.</p>
    </div>
  </div>
  <div class="foot"><span>{PROJECT_TITLE}</span><span>13</span></div>
</div>

<!-- 14 CONCLUSION -->
<div class="slide">
  <h2>13 · Conclusion</h2>
  <div class="kpis">
    <div class="kpi"><div class="l">Best ROC-AUC</div><div class="v">{auc:.4f}</div></div>
    <div class="kpi"><div class="l">Best F1</div><div class="v">{wf1:.4f}</div></div>
    <div class="kpi"><div class="l">Models compared</div><div class="v">21</div></div>
    <div class="kpi"><div class="l">Tuned models</div><div class="v">5</div></div>
    <div class="kpi"><div class="l">XAI techniques</div><div class="v">4</div></div>
  </div>
  <ul style="font-size:21px">
    <li>A <b>complete end-to-end ML application</b>: EDA → preprocessing →
        feature engineering → 21 models → tuning → evaluation → XAI → deployment.</li>
    <li>Risk is driven by <b>aggregate vulnerability</b>, not by any single
        indicator — the engineered features made this measurable.</li>
    <li>SHAP turns a high-performing model into an <b>auditable</b> one:
        every alert can be explained factor by factor.</li>
    <li>The deployed application converts a model into an
        <b>operational decision</b>: probability → band → action.</li>
  </ul>
  <div class="foot"><span>{PROJECT_TITLE}</span><span>14</span></div>
</div>

</div></body></html>""")
    return "".join(S)


def to_pdf() -> None:
    chrome = shutil.which("chromium") or shutil.which("chromium-browser") \
        or shutil.which("google-chrome")
    if chrome is None:
        print("[slides] no Chromium binary found - PDF not generated")
        return
    with tempfile.TemporaryDirectory() as profile:
        cmd = [
            chrome, "--headless", "--disable-gpu", "--no-sandbox",
            "--disable-dev-shm-usage", f"--user-data-dir={profile}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={PDF_OUT}", HTML_OUT.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=600)
    if PDF_OUT.exists():
        print(f"[slides] pdf -> {PDF_OUT} ({PDF_OUT.stat().st_size/1024:.0f} KB)")
    else:
        print("[slides] PDF failed:", res.stderr.decode()[-1500:])


def main() -> None:
    HTML_OUT.write_text(build(), encoding="utf-8")
    print(f"[slides] html -> {HTML_OUT}")
    to_pdf()


if __name__ == "__main__":
    main()
