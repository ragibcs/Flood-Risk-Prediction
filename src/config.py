"""
Central configuration for the CSE431 Flood Risk Prediction project.

Every path, constant, seed and hyper-parameter grid used anywhere in the
project lives here so that the whole pipeline is reproducible and auditable.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

ARTIFACTS_DIR = ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"

NOTEBOOKS_DIR = ROOT / "notebooks"
APP_DIR = ROOT / "app"
SCRIPTS_DIR = ROOT / "scripts"

for _d in (
    RAW_DIR, PROCESSED_DIR, FIGURES_DIR, MODELS_DIR, REPORTS_DIR,
    NOTEBOOKS_DIR, APP_DIR, SCRIPTS_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED = 42
random_state = SEED

# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
RAW_CSV = RAW_DIR / "flood.csv"
KAGGLE_TEST_CSV = RAW_DIR / "flood_kaggle_test.csv"

CANONICAL_PARQUET = PROCESSED_DIR / "flood_canonical.parquet"
TRAIN_PARQUET = PROCESSED_DIR / "flood_train.parquet"
TEST_PARQUET = PROCESSED_DIR / "flood_test.parquet"
FEATURE_PARQUET = PROCESSED_DIR / "flood_features.parquet"

#: Regression target - the continuous flood probability published by the
#: competition.
TARGET_REGRESSION = "FloodProbability"

#: Classification target - "high flood risk" event.
TARGET = "HighFloodRisk"

#: Decision threshold on ``FloodProbability`` that defines a high-risk event.
#: Chosen so that roughly one event in five is flagged: severe flooding is
#: comparatively rare, so the alert system must be tuned for precision while
#: still catching the damaging events.
RISK_THRESHOLD = 0.55

#: The 20 published risk indicators.
RAW_FEATURES: list[str] = [
    "MonsoonIntensity", "TopographyDrainage", "RiverManagement", "Deforestation",
    "Urbanization", "ClimateChange", "DamsQuality", "Siltation",
    "AgriculturalPractices", "Encroachments", "IneffectiveDisasterPreparedness",
    "DrainageSystems", "CoastalVulnerability", "Landslides", "Watersheds",
    "DeterioratingInfrastructure", "PopulationScore", "WetlandLoss",
    "InadequatePlanning", "PoliticalFactors",
]

#: Engineered features derived from the raw indicators.
ENGINEERED_FEATURES: list[str] = [
    "Infrastructure_Deficit",
    "Governance_Deficit",
    "Environmental_Stress",
    "Urban_Pressure",
    "Expert_Risk_Score",
    "Risk_Spread",
    "Infrastructure_Governance_Interaction",
    "Catchment_Resilience",
]

#: Source citation for the report.
DATASET_SOURCE = {
    "title": "Regression with a Flood Prediction Dataset (Kaggle Playground Series S4E5)",
    "kaggle_url": "https://www.kaggle.com/competitions/playground-series-s4e5",
    "data_url": "https://www.kaggle.com/competitions/playground-series-s4e5/data",
    "mirror_url": (
        "https://github.com/JamesSuryaPutra/Regression-with-a-Flood-Prediction-Dataset"
    ),
    "license": "Competition Terms of Use (open Kaggle competition data)",
    "citation": (
        "Kaggle. (2024). Regression with a Flood Prediction Dataset - "
        "Playground Series Season 4, Episode 5. Kaggle Competitions. "
        "https://www.kaggle.com/competitions/playground-series-s4e5"
    ),
}

# --------------------------------------------------------------------------- #
# Train / test split
# --------------------------------------------------------------------------- #
TEST_SIZE = 0.20

#: Maximum rows used for the *expensive* models (kernel methods, KNN, MLP).
SMALL_SAMPLE_SIZE = 50_000

#: Rows used for the model-comparison sweep.  Training all fifteen models on
#: the full 894k-row training split is unnecessary for a *ranking* exercise and
#: would take hours; the selected model is always retrained on the full split.
SWEEP_SAMPLE_SIZE = 300_000

# --------------------------------------------------------------------------- #
# Imbalanced-class handling
# --------------------------------------------------------------------------- #
IMBALANCE_STRATEGIES = ("none", "class_weight", "smote", "undersample")

# --------------------------------------------------------------------------- #
# Modelling
# --------------------------------------------------------------------------- #
#: Models whose training cost scales poorly with n.
SMALL_SAMPLE_MODELS = {"knn", "svc", "mlp"}

#: Base learners of the stacking ensemble.
STACK_BASE_ESTIMATORS = ["logreg", "rf", "gb"]
STACK_FINAL_ESTIMATOR = "logreg"

#: Hyper-parameter search budget.
RANDOM_SEARCH_ITERATIONS = 6
GRID_SEARCH_CV = 3

#: Rows used while searching (the winning configuration is refitted on the
#: full training split afterwards).
TUNING_SAMPLE_SIZE = 30_000

#: The SVM is searched without Platt scaling (``probability=False``) because
#: ROC-AUC only needs a decision function; enabling the internal five-fold
#: calibration would multiply the cost of every fit by five.  The final
#: model is refitted with ``probability=True`` so that the deployed pipeline
#: exposes calibrated probabilities.
SVM_SEARCH_WITHOUT_PROBABILITY = True

#: Bootstrap repetitions used for the statistical significance test.
N_BOOTSTRAP = 1000

# --------------------------------------------------------------------------- #
# Figure / report helpers
# --------------------------------------------------------------------------- #
FIGURE_DPI = 130
FIGURE_FORMAT = "png"

# --------------------------------------------------------------------------- #
# Streamlit app
# --------------------------------------------------------------------------- #
STREAMLIT_TITLE = "Flood Risk Prediction & Early-Warning System"
REGRESSOR_FILE = MODELS_DIR / "final_regressor.joblib"
CLASSIFIER_FILE = MODELS_DIR / "final_classifier.joblib"
METADATA_FILE = MODELS_DIR / "model_metadata.json"


def env_flag(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "y"}
