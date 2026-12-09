"""Model training: Pipeline + GridSearchCV + MLflow, the way the course teaches it.

- preprocessing inside the Pipeline (imputer/scaler refit inside every CV fold
  -> no leakage between folds)
- time-aware cross-validation: leave-one-DAY-out (GroupKFold by date), because
  neighbouring 10-min slots are almost identical and random folds would leak
- scoring = macro F1 (classes are imbalanced 40/40/20 and 'High' matters most)
- the test day is touched exactly once, by best_estimator_
- every run is tracked in MLflow; the best model is registered and can be
  served as a REST API (`mlflow models serve`)
"""
from __future__ import annotations

import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.ml.features import CAT, FEATURE_SETS
from src.utils import log

warnings.filterwarnings("ignore", category=UserWarning)


def preprocessor(features: list[str]) -> ColumnTransformer:
    cat = [c for c in features if c in CAT]
    num = [c for c in features if c not in CAT]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])


def model_grid(quick: bool = False) -> dict:
    if quick:
        return {
            "DecisionTree": (DecisionTreeClassifier(random_state=1),
                             {"model__max_depth": [6, 12], "model__class_weight": [None, "balanced"]}),
            "LogisticRegression": (LogisticRegression(max_iter=300),
                                   {"model__C": [0.1, 1.0]}),
            "RandomForest": (RandomForestClassifier(n_estimators=60, n_jobs=-1, random_state=1),
                             {"model__max_depth": [12, None]}),
            "GradientBoosting": (HistGradientBoostingClassifier(random_state=1),
                                 {"model__learning_rate": [0.1], "model__max_depth": [6]}),
        }
    # sized to finish in ~10-20 min on a free Colab CPU (2 cores)
    return {
        "DecisionTree": (DecisionTreeClassifier(random_state=1), {
            "model__criterion": ["gini", "entropy"], "model__max_depth": [6, 12, None],
            "model__min_samples_leaf": [5, 20], "model__class_weight": [None, "balanced"]}),
        "LogisticRegression": (LogisticRegression(max_iter=1000), {
            "model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]}),
        "KNN": (KNeighborsClassifier(), {
            "model__n_neighbors": [15, 31], "model__weights": ["uniform", "distance"]}),
        "RandomForest": (RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=1), {
            "model__max_depth": [14, None], "model__min_samples_leaf": [1, 5],
            "model__class_weight": [None, "balanced"]}),
        "GradientBoosting": (HistGradientBoostingClassifier(random_state=1), {
            "model__learning_rate": [0.05, 0.1], "model__max_depth": [6, None],
            "model__class_weight": [None, "balanced"]}),
    }


def _prep(ml: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    X = ml[features].copy()
    for c in X.columns:
        if c in CAT:
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    return X


def evaluate(y_true, y_pred) -> dict:
    return {"test_f1_macro": f1_score(y_true, y_pred, average="macro"),
            "test_f1_high": f1_score(y_true, y_pred, labels=["High"], average="macro"),
            "test_accuracy": accuracy_score(y_true, y_pred)}


def make_split(ml: pd.DataFrame, fs: str, sample: int | None = None, seed: int = 1):
    """Time split (hold out the last day) for planner/nowcast.

    For 'unseen_camera' the question is spatial ("can we predict a camera the
    model never saw?"), so 20% of the cameras are held out and CV groups are
    cameras instead of days.
    """
    if fs == "unseen_camera":
        cams = np.sort(ml["camera_id"].unique())
        rng = np.random.default_rng(seed)
        test_cams = rng.choice(cams, max(1, len(cams) // 5), replace=False)
        train, test = ml[~ml["camera_id"].isin(test_cams)], ml[ml["camera_id"].isin(test_cams)]
        groups = train["camera_id"]
        cv = GroupKFold(n_splits=5)
    else:
        train, test = ml[ml["split"] == "train"], ml[ml["split"] == "test"]
        groups = train["date"]
        cv = GroupKFold(n_splits=groups.nunique())
    if sample and len(train) > sample:
        train = train.sample(sample, random_state=seed)
        groups = groups.loc[train.index]
    return train, test, groups, cv


def train_all(ml: pd.DataFrame, feature_sets=("planner", "nowcast", "unseen_camera"),
              quick: bool = False, use_mlflow: bool = True, sample: int | None = None) -> pd.DataFrame:

    mlflow = None
    if use_mlflow:
        try:
            import mlflow  # noqa: F811
            mlflow.set_tracking_uri(f"sqlite:///{config.ROOT / 'mlflow.db'}")
            mlflow.set_experiment("bkk_congestion")
        except ImportError:
            mlflow = None

    results, best = [], {}
    for fs in feature_sets:
        feats = FEATURE_SETS[fs]
        train, test, groups, cv = make_split(ml, fs, sample)
        y_tr, y_te = train["target"], test["target"]
        log.info("[%s] train %s rows | test %s rows | CV groups %d | classes %s", fs,
                 f"{len(train):,}", f"{len(test):,}", groups.nunique(),
                 y_tr.value_counts(normalize=True).round(2).to_dict())
        X_tr, X_te = _prep(train, feats), _prep(test, feats)
        # baselines: any model must beat these to be worth anything
        dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
        results.append({"feature_set": fs, "model": "Baseline (majority)", "cv_f1_macro": np.nan,
                        **evaluate(y_te, dummy.predict(X_te)), "fit_s": 0, "best_params": "{}"})
        # the spatial side question gets the small grid: it is a robustness check
        for name, (est, grid) in model_grid(quick or fs == "unseen_camera").items():
            pipe = Pipeline([("prep", preprocessor(feats)), ("model", est)])
            gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=-1, refit=True)
            t0 = time.time()
            gs.fit(X_tr, y_tr, groups=groups)
            pred = gs.best_estimator_.predict(X_te)
            row = {"feature_set": fs, "model": name, "cv_f1_macro": gs.best_score_,
                   **evaluate(y_te, pred), "fit_s": round(time.time() - t0, 1),
                   "best_params": json.dumps({k.replace("model__", ""): v
                                              for k, v in gs.best_params_.items()})}
            results.append(row)
            log.info("%-13s %-18s cv F1=%.3f  test F1=%.3f  (%ss)", fs, name,
                     row["cv_f1_macro"], row["test_f1_macro"], row["fit_s"])
            if mlflow:
                with mlflow.start_run(run_name=f"{fs}-{name}"):
                    mlflow.log_params({"feature_set": fs, "model": name, **gs.best_params_})
                    mlflow.log_metrics({k: v for k, v in row.items()
                                        if k.startswith(("cv_", "test_"))})
            # model selection uses the CV score only (the test day stays unseen)
            if fs not in best or gs.best_score_ > best[fs]["cv"]:
                best[fs] = {"cv": gs.best_score_, "name": name, "est": gs.best_estimator_,
                            "pred": pred, "X_te": X_te, "y_te": y_te}

    res = pd.DataFrame(results)
    config.REPORTS.mkdir(exist_ok=True, parents=True)
    res.to_csv(config.REPORTS / "model_results.csv", index=False)

    for fs, b in best.items():
        y_te = b["y_te"]
        cm = confusion_matrix(y_te, b["pred"], labels=config.LEVELS)
        report = classification_report(y_te, b["pred"], labels=config.LEVELS, output_dict=True)
        imp = permutation_importance(b["est"], b["X_te"], y_te, scoring="f1_macro",
                                     n_repeats=3, random_state=1, n_jobs=-1)
        fi = pd.DataFrame({"feature": b["X_te"].columns, "importance": imp.importances_mean}) \
            .sort_values("importance", ascending=False)
        bundle = {"model": b["est"], "features": FEATURE_SETS[fs], "model_name": b["name"],
                  "cv_f1_macro": b["cv"], "confusion": cm.tolist(), "report": report,
                  "importance": fi, "labels": config.LEVELS}
        config.MODELS.mkdir(exist_ok=True, parents=True)
        joblib.dump(bundle, config.MODELS / f"congestion_{fs}.joblib")
        log.info("best %s model: %s (cv F1 %.3f) saved", fs, b["name"], b["cv"])
        if mlflow:
            try:
                from mlflow.models import infer_signature
                with mlflow.start_run(run_name=f"BEST-{fs}-{b['name']}"):
                    mlflow.log_metrics({"cv_f1_macro": b["cv"], **evaluate(y_te, b["pred"])})
                    sig = infer_signature(b["X_te"].head(50), b["pred"][:50])
                    # cloudpickle: you trust your own model file (default 'skops' rejects HistGB)
                    mlflow.sklearn.log_model(b["est"], name="model", signature=sig,
                                             serialization_format="cloudpickle",
                                             input_example=b["X_te"].head(3),
                                             registered_model_name=f"bkk_congestion_{fs}")
            except Exception as e:             # tracking must never break training
                log.warning("MLflow model logging failed: %s", e)
    return res
