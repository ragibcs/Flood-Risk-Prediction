# Flood Risk Prediction and Early-Warning System

**CSE431 — Machine Learning | End-to-End Machine Learning Application**

This project builds a reproducible machine-learning pipeline and Streamlit web
application that converts twenty socio-environmental risk indicators into a
**calibrated flood probability** and a **binary high-risk alert**, along with
SHAP-based feature explanations and preparedness recommendations.

## Team & Submission

- **Department:** Department of Computer Science and Engineering (CSE), Daffodil International University (DIU)
- **Submitted To:** Ms. Samia Nawshin, Assistant Professor, Department of CSE, DIU

| # | Name | Student ID |
|---|---|---|
| 1 | Ragib Hasan | 232-15-775 |
| 2 | Md. Asadulla Hel Galib | 232-15-270 |
| 3 | Tania Khatun | 232-15-856 |
| 4 | Mardia Ema | 232-15-501 |
| 5 | Sinthia Rahman | 232-15-525 |

---

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app/app.py           # launch the Streamlit application
```

To run the full training and evaluation pipeline from scratch:

```bash
python scripts/run_all.py          # EDA -> models -> tuning -> XAI -> report
python scripts/run_all.py --quick --skip-tuning   # fast smoke run
```

---

## Problem Statement

Given twenty socio-environmental risk indicators describing a region, estimate
the probability of a **high-risk flood event** (`FloodProbability >= 0.55`) and
explain the key contributing factors so disaster-management teams can act early.

---

## Dataset

| Property | Value |
|---|---|
| Title | Regression with a Flood Prediction Dataset — Kaggle Playground Series S4E5 |
| Source | https://www.kaggle.com/competitions/playground-series-s4e5 |
| Rows | 1,117,957 |
| Columns | 23 (`id` + 20 indicators + `FloodProbability` + derived `HighFloodRisk`) |
| Missing values | 0 |
| Duplicates | 0 |
| Class balance | ~4.03 : 1 (19.87% positive at threshold 0.55) |

`src/data_loader.py` downloads the dataset automatically using the Kaggle CLI
when credentials are available, or falls back to a public mirror.

---

## Pipeline Overview

| Stage | Module / Output | Summary |
|---|---|---|
| 1. Data collection | `src/data_loader.py` | Kaggle S4E5 dataset loading and stratified 80/20 split |
| 2. EDA | `src/eda.py` | 13 exploratory figures (`artifacts/figures/eda_*.png`) |
| 3. Preprocessing | `src/preprocess.py` | Leakage-free `Pipeline` (imputation, encoding, conditional scaling, winsorisation) |
| 4. Feature engineering | `src/features.py` | 8 domain features + correlation, RFE, and permutation screening |
| 5. Model development | `src/models.py` | 15 classifiers across 8 families + 6 regressors |
| 6. Hyper-parameter tuning | `src/tuning.py` | Grid and random search across 5 model families |
| 7. Evaluation | `src/evaluate.py` | Classification & regression metrics, ROC/PR curves, bootstrap test |
| 8. Explainability | `src/explain.py` | SHAP, permutation importance, LIME, and linear coefficients |
| 9. Web application | `app/app.py` | Deployed Streamlit prediction & explanation interface |

---

## Repository Structure

```text
.
├── app/
│   └── app.py                 # Streamlit early-warning application
├── artifacts/
│   ├── figures/               # EDA and evaluation plots
│   ├── models/                # trained pipelines and model metadata
│   └── reports/               # experiment metric tables (CSV / JSON)
├── data/
│   ├── raw/                   # dataset directory (.gitkeep)
│   └── processed/             # cached splits (.gitkeep)
├── notebooks/                 # exploratory, modelling, and XAI notebooks
├── reports/
│   ├── CSE431_Flood_Risk_Report.pdf
│   └── CSE431_Flood_Risk_Report_DIU.docx
├── scripts/
│   ├── run_all.py             # end-to-end training pipeline
│   ├── run_all.sh             # shell wrapper for full reproduction
│   ├── build_report.py        # report generator (Markdown -> HTML -> PDF)
│   └── build_slides.py        # presentation deck generator
├── slides/                    # presentation slides (HTML, PDF, PPTX)
├── src/                       # core ML library modules
├── tests/
│   └── test_pipeline.py
├── requirements.txt
└── README.md
```

---

## Tests

```bash
python -m pytest tests/ -v
```

## Reproducibility

- Random seed `42` is fixed across data splitting, sub-sampling, cross-validation,
  SMOTE, and model estimators.
- Model comparison sweeps run on a stratified 300,000-row sample; the final
  CatBoost classifier and LightGBM regressor are trained on the full 894,365-row
  training split.
- The report and slides can be rebuilt from saved experiment tables without
  retraining:

```bash
python scripts/build_report.py
python scripts/build_slides.py
```

## Deliverables

| Deliverable | Location |
|---|---|
| Project report (PDF) | `reports/CSE431_Flood_Risk_Report.pdf` |
| Project report (DOCX) | `reports/CSE431_Flood_Risk_Report_DIU.docx` |
| Source code | `src/` and `notebooks/` |
| Dataset source | https://www.kaggle.com/competitions/playground-series-s4e5 |
| Presentation slides (PDF) | `slides/CSE431_Flood_Risk_Slides.pdf` |
| Presentation slides (PPTX) | `slides/Flood Risk Prediction and Early-Warning System.pptx` |
| Web application | `app/app.py` |
