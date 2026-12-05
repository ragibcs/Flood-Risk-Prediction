#!/usr/bin/env python
"""
End-to-end pipeline runner for the CSE431 Flood Risk project.

    python scripts/run_all.py                 # full pipeline
    python scripts/run_all.py --quick         # smaller sweep (fast smoke test)
    python scripts/run_all.py --skip-tuning   # skip the (slow) search stage
    python scripts/run_all.py --stage eda     # run a single stage

Stages: eda -> sweep -> imbalance -> tuning -> explain -> final -> report
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")

from src import config as C  # noqa: E402
from src import eda as EDA  # noqa: E402
from src import evaluate as E  # noqa: E402
from src import explain as X  # noqa: E402
from src import experiment as EXP  # noqa: E402
from src import features as FE  # noqa: E402
from src import train_final as TF  # noqa: E402
from src import tuning as TUN  # noqa: E402

STAGES = ["eda", "sweep", "imbalance", "tuning", "ablation", "final", "explain",
          "report"]


def banner(msg: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {msg}")
    print("=" * 78, flush=True)


# --------------------------------------------------------------------------- #
def stage_eda() -> None:
    banner("STAGE 1/8  Exploratory Data Analysis")
    from src.data_loader import load_canonical

    df = load_canonical()
    EDA.run_eda(df)


# --------------------------------------------------------------------------- #
def stage_sweep(quick: bool = False) -> None:
    banner("STAGE 2/8  Model comparison sweep (15 classifiers)")
    sweep_size = 60_000 if quick else C.SWEEP_SAMPLE_SIZE
    t0 = time.time()

    clf = EXP.run_classification_sweep(strategy="class_weight",
                                       sweep_size=sweep_size,
                                       store_predictions=True)
    clf.to_csv(C.REPORTS_DIR / "model_comparison.csv", index=False)
    print(f"\n[{time.time()-t0:.0f}s] classification sweep done -> "
          f"{C.REPORTS_DIR/'model_comparison.csv'}")

    reg = None
    reg_path = C.REPORTS_DIR / "regression_comparison.csv"
    if reg_path.exists():
        reg = pd.read_csv(reg_path)
        print(f"[sweep] regression table reused from {reg_path.name}")
    else:
        reg = EXP.run_regression_sweep(sweep_size=sweep_size)
        reg.to_csv(reg_path, index=False)
        print(f"[{time.time()-t0:.0f}s] regression sweep done")

    # ---- headline figures ---------------------------------------------- #
    key = "roc_auc" if "roc_auc" in clf.columns and clf["roc_auc"].notna().any() else "f1"
    E.plot_model_comparison(clf, key, C.FIGURES_DIR / "model_comparison_rocauc.png",
                            "Classification models compared by ROC-AUC")
    E.plot_model_comparison(clf, "f1", C.FIGURES_DIR / "model_comparison_f1.png",
                            "Classification models compared by F1-score")
    E.plot_model_comparison(reg, "r2", C.FIGURES_DIR / "model_comparison_r2.png",
                            "Regression models compared by R²")
    E.plot_model_comparison(reg, "rmse", C.FIGURES_DIR / "model_comparison_rmse.png",
                            "Regression models compared by RMSE")

    # ---- figures derived from the stored test predictions -------------- #
    npz_path = C.REPORTS_DIR / "test_predictions.npz"
    if npz_path.exists():
        npz = np.load(npz_path, allow_pickle=False)
        y_true = npz["y_true"]
        label_keys = list(npz["label_keys"])

        # confusion matrix of the leader (no refitting needed)
        col = "roc_auc" if "roc_auc" in clf.columns else "f1"
        leader = clf.dropna(subset=[col]).sort_values(col, ascending=False).iloc[0]
        lname = str(leader["model"])
        if lname in label_keys:
            idx = label_keys.index(lname)
            labels = npz["labels"][idx]
            E.plot_confusion_matrix(y_true, labels,
                                    f"Confusion matrix – {lname}",
                                    C.FIGURES_DIR / "final_confusion_matrix.png")

        # ROC / PR curves for a representative subset of families
        wanted = [n for n in ["Logistic Regression", "Random Forest",
                              "Support Vector Machine (RBF)", "Gradient Boosting",
                              "LightGBM", "XGBoost"]
                  if n in npz.files]
        curves = {n: (y_true, npz[n]) for n in wanted}
        if curves:
            E.plot_roc_curves(curves, C.FIGURES_DIR / "roc_curves.png",
                              "ROC curves — selected models from different families")
            E.plot_pr_curves(curves, C.FIGURES_DIR / "pr_curves.png",
                             "Precision–Recall curves — selected models")
            print("    ROC / PR curves drawn from the stored predictions")

    # ---- learning curve for the leader --------------------------------- #
    train, test, feats = EXP.prepare_data(engineered=True)
    numeric = [c for c in feats if pd.api.types.is_numeric_dtype(train[c])]
    categorical = [c for c in feats if c not in numeric]
    from src.models import classification_models

    zoo = classification_models()
    leader_key = pick_best_classifier(clf)
    spec = zoo[leader_key]
    try:
        E.plot_learning_curve(
            lambda: EXP.make_pipeline(spec.estimator, "class_weight", numeric,
                                      categorical, spec.scale),
            EXP.stratified_subsample(train, sweep_size)[feats],
            EXP.stratified_subsample(train, sweep_size)[C.TARGET].astype(int),
            C.FIGURES_DIR / "learning_curve.png",
            f"Learning curve – {spec.name}", cv=3,
        )
    except Exception as exc:
        print("    learning curve skipped:", exc)


def pick_best_classifier(clf_table: pd.DataFrame) -> str:
    """Map the leader row of the results table back to its model key."""
    from src.models import classification_models

    zoo = classification_models()
    name_to_key = {v.name: k for k, v in zoo.items()}
    name_to_key["Stacking Classifier"] = "stack"
    col = "roc_auc" if "roc_auc" in clf_table.columns else "f1"
    ranked = clf_table.dropna(subset=[col]).sort_values(col, ascending=False)
    for _, row in ranked.iterrows():
        if row["model"] in name_to_key:
            return name_to_key[row["model"]]
    return "lgbm"


# --------------------------------------------------------------------------- #
def stage_imbalance(quick: bool = False) -> None:
    banner("STAGE 3/8  Class-imbalance strategies compared")
    sweep_size = 40_000 if quick else 120_000
    include = ["logreg", "rf", "gb", "lgbm", "xgb"] if not quick else ["logreg", "rf"]

    frames = []
    for strategy in C.IMBALANCE_STRATEGIES:
        try:
            t = EXP.run_classification_sweep(strategy=strategy, include=include,
                                             include_ensemble=False,
                                             sweep_size=sweep_size)
            frames.append(t)
        except Exception as exc:
            print(f"    strategy '{strategy}' failed: {exc}")
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(C.REPORTS_DIR / "imbalance_comparison.csv", index=False)

    piv = df.pivot_table(index="model", columns="strategy", values="f1")
    piv.to_csv(C.REPORTS_DIR / "imbalance_comparison_pivot.csv")

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    for ax, metric in zip(axes, ["f1", "recall"]):
        piv2 = df.pivot_table(index="model", columns="strategy", values=metric)
        piv2.plot(kind="bar", ax=ax, width=0.8,
                  color=["#8FA9C4", "#C44E52", "#55A868", "#DD8452"])
        ax.set_title(f"{metric.upper()} by imbalance strategy", fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(metric.upper())
        ax.legend(title="strategy", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", rotation=15, labelsize=9)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "imbalance_strategies.png", dpi=C.FIGURE_DPI)
    plt.close(fig)
    print(f"[imbalance] comparison written -> {C.REPORTS_DIR/'imbalance_comparison.csv'}")


# --------------------------------------------------------------------------- #
def stage_tuning(quick: bool = False) -> None:
    banner("STAGE 4/8  Hyper-parameter tuning")
    keys = ["rf", "logreg"] if quick else ["rf", "xgb", "lgbm", "cat", "svc", "mlp"]
    size = 30_000 if quick else C.TUNING_SAMPLE_SIZE
    df = TUN.tune_all(keys=keys, sweep_size=size)
    if len(df):
        TUN.plot_tuning_comparison(df, C.FIGURES_DIR / "tuning_before_after.png")
    print(f"[tuning] summary written -> {C.REPORTS_DIR/'tuning_summary.csv'}")


# --------------------------------------------------------------------------- #
def stage_ablation(quick: bool = False) -> None:
    banner("STAGE 5/8  Feature-engineering ablation")
    clf_table = pd.read_csv(C.REPORTS_DIR / "model_comparison.csv")
    key = pick_best_classifier(clf_table)
    size = 60_000 if quick else 150_000

    # RFE-selected subset, computed on the same training data
    from sklearn.ensemble import GradientBoostingClassifier

    from src import features as FE
    from src.data_loader import load_canonical

    df = load_canonical()
    sub = EXP.stratified_subsample(df, 25_000)
    eng = FE.create_features(sub)
    exclude = {"id", C.TARGET, C.TARGET_REGRESSION}
    numeric = [c for c in eng.columns if c not in exclude and pd.api.types.is_numeric_dtype(eng[c])]
    selected = FE.rfe_select(
        GradientBoostingClassifier(n_estimators=60, max_depth=3,
                                   random_state=C.SEED),
        eng[numeric], eng[C.TARGET].astype(int), cv=3,
    )
    print(f"    RFE selected {len(selected)} features", flush=True)
    pd.Series(selected).to_csv(C.REPORTS_DIR / "rfe_selected_features.csv",
                               index=False, header=["feature"])

    abl = EXP.run_feature_ablation(model_key=key, sweep_size=size,
                                   selected_features=selected)
    print(abl.to_string(index=False), flush=True)

    E.plot_model_comparison(
        abl, "roc_auc", C.FIGURES_DIR / "feature_ablation.png",
        "Feature-set ablation - ROC-AUC", higher_is_better=True)
    print(f"[ablation] written -> {C.REPORTS_DIR/'feature_ablation.csv'}", flush=True)


# --------------------------------------------------------------------------- #
def stage_explain() -> None:
    banner("STAGE 7/8  Explainability (SHAP, permutation importance, LIME)")
    import joblib

    if not C.CLASSIFIER_FILE.exists():
        print("    final model not trained yet - run the 'final' stage first")
        return

    pipe = joblib.load(C.CLASSIFIER_FILE)
    train = pd.read_parquet(C.PROCESSED_DIR / "app_train_features.parquet")
    test = pd.read_parquet(C.PROCESSED_DIR / "app_test_features.parquet")
    feats = meta_features(train)

    X_eval = test[feats].head(4000)
    y_eval = test[C.TARGET].astype(int).head(4000)

    # ---- permutation importance ---------------------------------------- #
    imp = X.permutation_importance_table(pipe, X_eval, y_eval, n_repeats=5)
    imp.to_csv(C.REPORTS_DIR / "permutation_importance.csv", index=False)
    X.plot_permutation_importance(imp, C.FIGURES_DIR / "permutation_importance.png",
                                  "Permutation importance (drop in ROC-AUC)")
    print("    permutation importance done", flush=True)

    # ---- SHAP ------------------------------------------------------------ #
    try:
        result = X.shap_explain(pipe, test[feats].head(4000))
        X.plot_shap_beeswarm(result, C.FIGURES_DIR / "shap_beeswarm.png",
                             "SHAP summary – global feature attribution")
        bar = X.plot_shap_bar(result, C.FIGURES_DIR / "shap_global_importance.png",
                              "Global SHAP importance (mean |SHAP value|)")
        bar.to_csv(C.REPORTS_DIR / "shap_global_importance.csv", index=False)
        local = X.plot_shap_local(result, 0, C.FIGURES_DIR / "shap_local_example.png",
                                  "SHAP local explanation – one individual prediction")
        local.to_csv(C.REPORTS_DIR / "shap_local_example.csv", index=False)
        print("    SHAP done", flush=True)
    except Exception as exc:
        print("    SHAP failed:", exc, flush=True)

    # ---- linear reference ------------------------------------------------ #
    from sklearn.linear_model import LogisticRegression

    from src.experiment import make_pipeline

    numeric = [c for c in feats if pd.api.types.is_numeric_dtype(train[c])]
    lin = make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"),
                        "class_weight", numeric, [], True)
    lin.fit(train[feats], train[C.TARGET].astype(int))
    coef = X.linear_coefficients(lin, C.REPORTS_DIR / "logistic_coefficients.csv")
    X.plot_linear_coefficients(coef, C.FIGURES_DIR / "logistic_coefficients.png",
                               "Logistic-regression coefficients (interpretable reference)")
    print("    linear coefficients done", flush=True)

    # ---- LIME ------------------------------------------------------------- #
    try:
        exp = X.lime_explanation(lin, test[feats].head(500))
        if exp is not None:
            X.plot_lime(exp, C.FIGURES_DIR / "lime_explanation.png",
                        "LIME local explanation (cross-check on SHAP)")
            print("    LIME done", flush=True)
    except Exception as exc:
        print("    LIME skipped:", exc, flush=True)


def meta_features(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in {"id", C.TARGET, C.TARGET_REGRESSION}]


# --------------------------------------------------------------------------- #
def stage_final() -> None:
    banner("STAGE 6/8  Final model training (full training split)")
    clf_table = pd.read_csv(C.REPORTS_DIR / "model_comparison.csv")
    key = pick_best_classifier(clf_table)
    print(f"[final] winner of the sweep: {key}")

    strategy = "class_weight"
    tuning_file = C.REPORTS_DIR / "tuning_summary.json"
    if tuning_file.exists():
        results = json.loads(tuning_file.read_text())
        best = max(results, key=lambda r: r["after"].get("roc_auc", 0))
        print(f"[final] best tuned model: {best['model_key']} "
              f"(ROC-AUC {best['after'].get('roc_auc', 0):.4f})")
        key = best["model_key"]

    TF.build_all(model_key=key, strategy=strategy)

    # ---- regression diagnostics on the held-out test split -------------- #
    try:
        import joblib

        reg_pipe = joblib.load(C.REGRESSOR_FILE)
        test = pd.read_parquet(C.PROCESSED_DIR / "app_test_features.parquet")
        feats = [c for c in test.columns
                 if c not in {"id", C.TARGET, C.TARGET_REGRESSION}]
        E.plot_regression_diagnostics(
            test[C.TARGET_REGRESSION], reg_pipe.predict(test[feats]),
            C.FIGURES_DIR / "regression_diagnostics.png",
            f"Regression diagnostics – {key} regressor",
        )
        print("[final] regression diagnostics written")
    except Exception as exc:
        print("    regression diagnostics skipped:", exc)

    print("[final] done")


# --------------------------------------------------------------------------- #
def stage_report() -> None:
    banner("STAGE 8/8  Report + slides rendering")
    import subprocess

    for script in ["build_report.py", "build_slides.py"]:
        path = ROOT / "scripts" / script
        if path.exists():
            print(f"[report] running {script}")
            subprocess.run([sys.executable, str(path)], check=False)
    print("[report] done")


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="small sweep sizes for a fast smoke test")
    ap.add_argument("--skip-tuning", action="store_true")
    ap.add_argument("--stage", choices=STAGES, help="run only this stage")
    args = ap.parse_args()

    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    todo = [args.stage] if args.stage else STAGES
    if args.skip_tuning and "tuning" in todo:
        todo.remove("tuning")

    t0 = time.time()
    for stage in todo:
        if stage == "eda":
            stage_eda()
        elif stage == "sweep":
            stage_sweep(args.quick)
        elif stage == "imbalance":
            stage_imbalance(args.quick)
        elif stage == "tuning":
            stage_tuning(args.quick)
        elif stage == "ablation":
            stage_ablation(args.quick)
        elif stage == "explain":
            stage_explain()
        elif stage == "final":
            stage_final()
        elif stage == "report":
            stage_report()
    print(f"\nAll requested stages finished in {time.time() - t0:.0f}s.")


if __name__ == "__main__":
    main()
