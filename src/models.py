"""
Model zoo.

Fifteen classifiers spanning eight algorithm families, plus a small
regression sub-experiment (Linear/Ridge/Lasso) on the continuous risk score.

Every entry declares whether it needs scaled inputs and whether it supports
sample weights / class weights, which lets the experiment harness treat all
models uniformly and fairly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config as C

try:  # optional boosting libraries
    from xgboost import XGBClassifier

    HAS_XGB = True
except Exception:  # pragma: no cover
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier

    HAS_LGBM = True
except Exception:  # pragma: no cover
    HAS_LGBM = False

try:
    from catboost import CatBoostClassifier

    HAS_CAT = True
except Exception:  # pragma: no cover
    HAS_CAT = False


# --------------------------------------------------------------------------- #
@dataclass
class ModelSpec:
    """Everything the harness needs to know about one model."""

    key: str
    name: str
    family: str
    estimator: Any
    scale: bool = False
    supports_class_weight: bool = False
    supports_sample_weight: bool = True
    needs_small_sample: bool = False
    sample_size: int | None = None
    hyperparams: dict = field(default_factory=dict)
    notes: str = ""


# --------------------------------------------------------------------------- #
# Classification zoo
# --------------------------------------------------------------------------- #
def classification_models(seed: int = C.SEED) -> dict[str, ModelSpec]:
    """Return the full classifier registry keyed by short name."""
    zoo: dict[str, ModelSpec] = {}

    # ---------------- Linear family ---------------------------------------- #
    zoo["logreg"] = ModelSpec(
        key="logreg",
        name="Logistic Regression",
        family="Linear",
        estimator=LogisticRegression(
            max_iter=2000, C=1.0, class_weight="balanced", random_state=seed
        ),
        scale=True,
        supports_class_weight=True,
    )

    # ---------------- Distance-based -------------------------------------- #
    zoo["knn"] = ModelSpec(
        key="knn",
        name="K-Nearest Neighbors",
        family="Distance-Based",
        estimator=KNeighborsClassifier(n_neighbors=25, weights="distance", n_jobs=-1),
        scale=True,
        needs_small_sample=True,
        sample_size=C.SMALL_SAMPLE_SIZE,
        notes="Quadratic cost in n; trained on a stratified sub-sample.",
    )

    # ---------------- Tree-based ------------------------------------------- #
    zoo["dt"] = ModelSpec(
        key="dt",
        name="Decision Tree",
        family="Tree-Based",
        estimator=DecisionTreeClassifier(
            max_depth=18, min_samples_leaf=40, class_weight="balanced", random_state=seed
        ),
        supports_class_weight=True,
    )
    zoo["rf"] = ModelSpec(
        key="rf",
        name="Random Forest",
        family="Tree-Based",
        estimator=RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
        supports_class_weight=True,
    )
    zoo["et"] = ModelSpec(
        key="et",
        name="Extra Trees",
        family="Tree-Based",
        estimator=ExtraTreesClassifier(
            n_estimators=400,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
        supports_class_weight=True,
    )

    # ---------------- Boosting --------------------------------------------- #
    zoo["ada"] = ModelSpec(
        key="ada",
        name="AdaBoost",
        family="Boosting",
        estimator=AdaBoostClassifier(
            n_estimators=200, learning_rate=0.5, random_state=seed
        ),
    )
    zoo["gb"] = ModelSpec(
        key="gb",
        name="Gradient Boosting",
        family="Boosting",
        estimator=GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=3,
            subsample=0.9,
            random_state=seed,
        ),
    )
    if HAS_XGB:
        zoo["xgb"] = ModelSpec(
            key="xgb",
            name="XGBoost",
            family="Boosting",
            estimator=XGBClassifier(
                n_estimators=400,
                learning_rate=0.08,
                max_depth=6,
                min_child_weight=5,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=1.0,
                tree_method="hist",
                n_jobs=-1,
                random_state=seed,
                eval_metric="logloss",
                verbosity=0,
            ),
        )
    if HAS_LGBM:
        zoo["lgbm"] = ModelSpec(
            key="lgbm",
            name="LightGBM",
            family="Boosting",
            estimator=LGBMClassifier(
                n_estimators=500,
                learning_rate=0.06,
                num_leaves=63,
                max_depth=-1,
                subsample=0.9,
                subsample_freq=1,
                colsample_bytree=0.9,
                class_weight="balanced",
                n_jobs=-1,
                random_state=seed,
                verbose=-1,
            ),
            supports_class_weight=True,
        )
    if HAS_CAT:
        zoo["cat"] = ModelSpec(
            key="cat",
            name="CatBoost",
            family="Boosting",
            estimator=CatBoostClassifier(
                iterations=500,
                learning_rate=0.08,
                depth=7,
                l2_leaf_reg=3.0,
                auto_class_weights="Balanced",
                random_seed=seed,
                verbose=False,
                allow_writing_files=False,
            ),
        )

    # ---------------- Kernel-based ----------------------------------------- #
    zoo["svc"] = ModelSpec(
        key="svc",
        name="Support Vector Machine (RBF)",
        family="Kernel-Based",
        estimator=SVC(
            C=5.0,
            gamma="scale",
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            cache_size=4000,
            random_state=seed,
        ),
        scale=True,
        supports_class_weight=True,
        needs_small_sample=True,
        sample_size=25_000,
        notes="O(n^2) kernel evaluation; trained on a stratified sub-sample.",
    )

    # ---------------- Probabilistic ---------------------------------------- #
    zoo["gnb"] = ModelSpec(
        key="gnb",
        name="Gaussian Naive Bayes",
        family="Probabilistic",
        estimator=GaussianNB(var_smoothing=1e-9),
        scale=True,
    )

    # ---------------- Neural network --------------------------------------- #
    zoo["mlp"] = ModelSpec(
        key="mlp",
        name="Multi-Layer Perceptron",
        family="Neural Network",
        estimator=MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=512,
            learning_rate_init=1e-3,
            max_iter=60,
            early_stopping=True,
            n_iter_no_change=8,
            random_state=seed,
        ),
        scale=True,
        needs_small_sample=True,
        sample_size=C.SMALL_SAMPLE_SIZE,
        notes="Trained on a stratified sub-sample for tractable runtime.",
    )

    # ---------------- Advanced ensembles ----------------------------------- #
    from sklearn.ensemble import VotingClassifier

    voting_members = [m for k, m in zoo.items() if k in {"logreg", "rf", "gb"}]
    zoo["voting"] = ModelSpec(
        key="voting",
        name="Voting Classifier (soft)",
        family="Advanced Ensemble",
        estimator=VotingClassifier(
            estimators=[(m.key, m.estimator) for m in voting_members], voting="soft"
        ),
        supports_class_weight=False,
    )

    return zoo


def ensemble_models(zoo: dict[str, ModelSpec], seed: int = C.SEED) -> ModelSpec:
    """Stacked ensemble built from the strongest base learners.

    The base learners are deliberately *lighter* than their stand-alone
    counterparts (fewer trees) because `StackingClassifier` refits every base
    learner once per cross-validation fold; using the full-size models would
    multiply an already expensive fit by the number of folds.
    """
    from sklearn.ensemble import StackingClassifier

    base = [
        ("logreg", LogisticRegression(max_iter=2000, C=1.0,
                                      class_weight="balanced", random_state=seed)),
        ("rf", RandomForestClassifier(
            n_estimators=250, min_samples_leaf=5, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed)),
        ("gb", GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.1, max_depth=3, subsample=0.9,
            random_state=seed)),
    ]
    base = [(k, v) for k, v in base if k in C.STACK_BASE_ESTIMATORS]
    final = (
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
        if C.STACK_FINAL_ESTIMATOR == "logreg"
        else None
    )

    return ModelSpec(
        key="stack",
        name="Stacking Classifier",
        family="Advanced Ensemble",
        estimator=StackingClassifier(
            estimators=base,
            final_estimator=final,
            cv=3,
            stack_method="predict_proba",
            n_jobs=-1,
            passthrough=False,
        ),
    )


# --------------------------------------------------------------------------- #
# Regression sub-experiment
# --------------------------------------------------------------------------- #
def regression_models(seed: int = C.SEED) -> dict[str, ModelSpec]:
    """Linear models for the auxiliary continuous-risk regression task."""
    return {
        "linear": ModelSpec(
            key="linear",
            name="Linear Regression",
            family="Linear",
            estimator=LinearRegression(),
            scale=True,
        ),
        "ridge": ModelSpec(
            key="ridge",
            name="Ridge Regression",
            family="Linear",
            estimator=Ridge(alpha=1.0, random_state=seed),
            scale=True,
        ),
        "lasso": ModelSpec(
            key="lasso",
            name="Lasso Regression",
            family="Linear",
            estimator=Lasso(alpha=0.001, max_iter=5000, random_state=seed),
            scale=True,
        ),
    }
