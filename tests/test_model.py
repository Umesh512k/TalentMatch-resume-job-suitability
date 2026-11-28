"""Tests for feature engineering, model training, and saved model loading."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.feature_engineering import BASE_FEATURE_NAMES, PairFeatureExtractor


def test_pair_feature_extractor_prevents_leakage_and_matches_shape() -> None:
    train_df = pd.DataFrame([
        {
            "resume_text": "Python, SQL, Pandas, 3 years experience, B.Tech Computer Science",
            "job_description": "Hiring Python Developer. Mandatory: Python, SQL. 2+ years.",
        },
        {
            "resume_text": "Java, Spring Boot, Hibernate, 4 years experience",
            "job_description": "Hiring Java Developer. Mandatory: Java, Spring Boot, SQL. 3+ years.",
        },
        {
            "resume_text": "Sales executive with communication and Excel skills.",
            "job_description": "Hiring ML Engineer. Mandatory: Python, Scikit-learn, Docker.",
        },
    ])
    test_df = pd.DataFrame([
        {
            "resume_text": "Python, Rust, LangGraph, 2 years experience",
            "job_description": "Hiring AI Systems Engineer. Mandatory: Python, Docker.",
        }
    ])

    extractor = PairFeatureExtractor(n_lsa_components=4)
    X_train = extractor.fit_transform(train_df)
    X_test = extractor.transform(test_df)

    assert X_train.shape == (3, 25 + 4)
    assert X_test.shape == (1, 25 + 4)
    assert not np.isnan(X_train).any()
    assert not np.isnan(X_test).any()
    assert len(extractor.get_feature_names_out()) == len(BASE_FEATURE_NAMES)


def test_mini_pipeline_training_and_persisted_model_loading() -> None:
    df = pd.read_csv("data/processed/resumes_jobs_clean.csv").head(40)
    pipe = Pipeline([
        ("features", PairFeatureExtractor(n_lsa_components=6, random_state=42)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, random_state=42)),
    ])
    pipe.fit(df[["resume_text", "job_description"]], df["suitability_label"])
    preds = pipe.predict(df[["resume_text", "job_description"]].head(5))
    assert len(preds) == 5

    # Verify the actual trained production artifact exists and loads cleanly
    prod_model_path = Path("models/suitability_model.joblib")
    assert prod_model_path.exists(), "Run `python train.py` before running model loading tests."
    loaded = joblib.load(prod_model_path)
    out = loaded.predict(df[["resume_text", "job_description"]].head(3))
    assert len(out) == 3
