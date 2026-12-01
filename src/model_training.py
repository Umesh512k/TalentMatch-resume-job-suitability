"""Model training, cross-validation, hyperparameter tuning, and model selection.

Establishes a DummyClassifier baseline and compares three genuine ML model families
(Logistic Regression, Random Forest, Gradient Boosting) inside leakage-free
Scikit-learn Pipelines using Stratified 5-Fold Cross-Validation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.feature_engineering import PairFeatureExtractor

RANDOM_SEED = 42
CLASSES = ["Unsuitable", "Partially Suitable", "Suitable"]


def split_train_test(
    df: pd.DataFrame,
    test_size: float = 0.20,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create a reproducible stratified train/test split keeping test untouched during CV."""
    strat_key = df["suitability_label"].astype(str) + "__" + df["job_category"].astype(str)
    if strat_key.value_counts().min() < 2:
        strat_key = df["suitability_label"]
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=strat_key,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def _build_pipeline(estimator: Any) -> Pipeline:
    return Pipeline([
        ("features", PairFeatureExtractor(random_state=RANDOM_SEED)),
        ("scaler", StandardScaler()),
        ("clf", estimator),
    ])


def train_and_select_models(
    clean_csv_path: str | Path = "data/processed/resumes_jobs_clean.csv",
    models_dir: str | Path = "models",
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Train baseline + 3 ML models with 5-fold CV, select winner by CV Macro F1."""
    df = pd.read_csv(clean_csv_path)
    train_df, test_df = split_train_test(df, test_size=0.20, seed=seed)

    X_train = train_df[["resume_text", "job_description"]].copy()
    y_train = np.asarray(train_df["suitability_label"].astype(str).tolist(), dtype=object)
    X_test = test_df[["resume_text", "job_description"]].copy()
    y_test = np.asarray(test_df["suitability_label"].astype(str).tolist(), dtype=object)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    # Fit PairFeatureExtractor + StandardScaler strictly inside each CV training fold once
    # so hyperparameter grids evaluate without repeating TF-IDF/SVD 100+ times and with zero leakage.
    print("  -> Extracting leakage-free features across 5 Stratified CV folds...", flush=True)
    t_feat = time.perf_counter()
    fold_cache: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in cv.split(X_train, y_train):
        extractor = PairFeatureExtractor(random_state=seed)
        scaler = StandardScaler()
        F_tr = scaler.fit_transform(extractor.fit_transform(X_train.iloc[tr_idx]))
        F_va = scaler.transform(extractor.transform(X_train.iloc[va_idx]))
        fold_cache.append((F_tr, y_train[tr_idx], F_va, y_train[va_idx]))
    print(f"     5-fold feature extraction ready in {time.perf_counter() - t_feat:.1f}s.", flush=True)

    candidates: List[Dict[str, Any]] = [
        {
            "name": "Dummy Classifier (Most Frequent Baseline)",
            "key": "dummy_baseline",
            "estimator": DummyClassifier(strategy="most_frequent"),
            "param_grid": {"strategy": ["most_frequent"]},
        },
        {
            "name": "Logistic Regression",
            "key": "logistic_regression",
            "estimator": LogisticRegression(max_iter=2000, random_state=seed),
            "param_grid": {
                "C": [0.25, 1.0, 4.0],
                "class_weight": [None, "balanced"],
            },
        },
        {
            "name": "Random Forest",
            "key": "random_forest",
            "estimator": RandomForestClassifier(random_state=seed, n_jobs=-1),
            "param_grid": {
                "n_estimators": [150, 250],
                "max_depth": [8, 12],
                "min_samples_leaf": [2, 4],
                "class_weight": [None, "balanced"],
            },
        },
        {
            "name": "Gradient Boosting",
            "key": "gradient_boosting",
            "estimator": GradientBoostingClassifier(random_state=seed),
            "param_grid": {
                "n_estimators": [120, 200],
                "learning_rate": [0.05, 0.1],
                "max_depth": [3, 4],
            },
        },
    ]

    # Fit full training feature matrix once for refitting best pipelines cleanly
    full_extractor = PairFeatureExtractor(random_state=seed)
    full_scaler = StandardScaler()
    F_full_train = full_scaler.fit_transform(full_extractor.fit_transform(X_train))

    experiment_results: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Pipeline] = {}

    for spec in candidates:
        t0 = time.perf_counter()
        best_score = -1.0
        best_stats: Dict[str, Any] = {}
        best_params: Dict[str, Any] = {}

        for params in ParameterGrid(spec["param_grid"]):
            val_macro, val_weighted, val_acc, tr_macro = [], [], [], []
            for F_tr, y_tr, F_va, y_va in fold_cache:
                clf = clone(spec["estimator"]).set_params(**params)
                clf.fit(F_tr, y_tr)
                tr_pred = clf.predict(F_tr)
                va_pred = clf.predict(F_va)
                tr_macro.append(f1_score(y_tr, tr_pred, average="macro"))
                val_macro.append(f1_score(y_va, va_pred, average="macro"))
                val_weighted.append(f1_score(y_va, va_pred, average="weighted"))
                val_acc.append(accuracy_score(y_va, va_pred))

            mean_macro = float(np.mean(val_macro))
            if mean_macro > best_score:
                best_score = mean_macro
                best_params = dict(params)
                best_stats = {
                    "cv_macro_f1_mean": mean_macro,
                    "cv_macro_f1_std": float(np.std(val_macro)),
                    "cv_weighted_f1_mean": float(np.mean(val_weighted)),
                    "cv_accuracy_mean": float(np.mean(val_acc)),
                    "cv_train_macro_f1_mean": float(np.mean(tr_macro)),
                }

        # Refit winning estimator on full X_train and package as full end-to-end Pipeline
        best_clf = clone(spec["estimator"]).set_params(**best_params)
        best_clf.fit(F_full_train, y_train)
        full_pipe = Pipeline([
            ("features", full_extractor),
            ("scaler", full_scaler),
            ("clf", best_clf),
        ])
        fitted_models[spec["key"]] = full_pipe

        train_preds = best_clf.predict(F_full_train)
        train_macro_f1 = float(f1_score(y_train, train_preds, average="macro"))
        train_acc = float(accuracy_score(y_train, train_preds))
        elapsed = time.perf_counter() - t0

        print(
            f"  -> {spec['name']}: CV Macro F1 = {best_stats['cv_macro_f1_mean']:.4f} "
            f"(+/- {best_stats['cv_macro_f1_std']:.4f}) in {elapsed:.1f}s",
            flush=True,
        )

        experiment_results.append({
            "name": spec["name"],
            "key": spec["key"],
            "best_params": best_params,
            **best_stats,
            "full_train_macro_f1": train_macro_f1,
            "full_train_accuracy": train_acc,
            "fit_time_sec": round(elapsed, 2),
        })

    # Select best non-baseline model strictly using CV Macro F1 (never test metrics)
    non_baseline = [r for r in experiment_results if r["key"] != "dummy_baseline"]
    selected = max(non_baseline, key=lambda r: r["cv_macro_f1_mean"])
    selected_key = selected["key"]
    selected_pipeline = fitted_models[selected_key]

    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "suitability_model.joblib"
    joblib.dump(selected_pipeline, model_path)

    metadata = {
        "selected_model_key": selected_key,
        "selected_model_name": selected["name"],
        "selection_criterion": "Highest 5-fold Stratified CV Macro F1 (without inspecting holdout test set)",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "classes": list(selected_pipeline.named_steps["clf"].classes_),
        "feature_names": selected_pipeline.named_steps["features"].get_feature_names_out(),
        "cv_results": experiment_results,
    }
    (out_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "train_df": train_df,
        "test_df": test_df,
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "fitted_models": fitted_models,
        "experiment_results": experiment_results,
        "selected_key": selected_key,
        "selected_pipeline": selected_pipeline,
        "metadata": metadata,
    }
