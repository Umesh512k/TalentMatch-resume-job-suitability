"""Public inference module exposing predict(resume, job_description).

Loads the trained Scikit-learn Pipeline from models/suitability_model.joblib once
and caches it in memory. Works completely independently of Streamlit.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.feature_engineering import compute_structured_pair_signals
from src.prediction_explanation import (
    assess_experience,
    assess_qualification,
    build_explanation,
    compute_matching_score,
)
from src.preprocessing import clean_text

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "suitability_model.joblib"


@lru_cache(maxsize=2)
def load_trained_pipeline(model_path: str = str(DEFAULT_MODEL_PATH)) -> Pipeline:
    """Load and cache the persisted Scikit-learn model pipeline."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{path}'. Run `python train.py` first to generate it."
        )
    return joblib.load(path)


def _validation_fallback(reason: str) -> Dict[str, Any]:
    return {
        "matching_score": 0,
        "suitability": "Unsuitable",
        "matched_skills": [],
        "missing_mandatory_requirements": [],
        "experience_assessment": "Unverified: Unable to evaluate due to missing input text.",
        "qualification_assessment": "Unverified: Unable to evaluate due to missing input text.",
        "prediction_explanation": reason,
    }


def predict(
    resume: str,
    job_description: str,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> Dict[str, Any]:
    """Evaluate candidate resume against a job description using the trained ML pipeline.

    Returns a strictly JSON-serializable dictionary with matching score (0-100),
    suitability class, matched skills, missing mandatory requirements,
    experience & qualification assessments, and grounded explanation.
    """
    if not isinstance(resume, str) or not clean_text(resume):
        return _validation_fallback(
            "Invalid or empty resume input: please provide non-empty resume text or a readable PDF."
        )
    if not isinstance(job_description, str) or not clean_text(job_description):
        return _validation_fallback(
            "Invalid or empty job description input: please provide the target job description."
        )

    cleaned_resume = clean_text(resume)
    cleaned_jd = clean_text(job_description)

    short_warning = None
    if len(cleaned_resume.split()) < 6 or len(cleaned_jd.split()) < 6:
        short_warning = (
            "Input text is very short (< 6 words); prediction confidence may be lower due to limited context."
        )

    pipeline = load_trained_pipeline(str(model_path))
    input_df = pd.DataFrame([{"resume_text": cleaned_resume, "job_description": cleaned_jd}])

    features_mat = pipeline.named_steps["features"].transform(input_df)
    tfidf_word_cos = float(features_mat[0][0])

    predicted_label = str(pipeline.predict(input_df)[0])
    probs_arr = pipeline.predict_proba(input_df)[0]
    classes = list(pipeline.named_steps["clf"].classes_)
    class_probs = {str(cls): float(p) for cls, p in zip(classes, probs_arr)}

    matching_score = compute_matching_score(class_probs, predicted_label)
    signals = compute_structured_pair_signals(cleaned_resume, cleaned_jd)

    res_prof = signals["resume_profile"]
    jd_reqs = signals["jd_requirements"]
    exp_assessment = assess_experience(
        res_prof["experience_years"],
        jd_reqs["required_experience_years"],
    )
    qual_assessment = assess_qualification(
        res_prof["education_rank"],
        res_prof["education_label"],
        res_prof["education_tech_relevant"],
        jd_reqs["required_education_rank"],
        jd_reqs["required_education_label"],
    )
    explanation = build_explanation(
        predicted_label=predicted_label,
        matching_score=matching_score,
        class_probs=class_probs,
        signals=signals,
        tfidf_word_cos=tfidf_word_cos,
        exp_assessment=exp_assessment,
        qual_assessment=qual_assessment,
        short_input_warning=short_warning,
    )

    return {
        "matching_score": int(matching_score),
        "suitability": str(predicted_label),
        "matched_skills": [str(s) for s in signals["matched_skills"]],
        "missing_mandatory_requirements": [str(s) for s in signals["missing_mandatory_skills"]],
        "experience_assessment": str(exp_assessment),
        "qualification_assessment": str(qual_assessment),
        "prediction_explanation": str(explanation),
    }


if __name__ == "__main__":
    import json

    sample_resume = (
        "Priya Sharma | Python & ML Developer\n"
        "Experience: 2 years of experience building REST APIs and ML pipelines.\n"
        "Education: B.Tech in Computer Science\n"
        "Skills: Python, Pandas, Scikit-learn, ML, SQL, Git, Docker"
    )
    sample_jd = (
        "Job Title: Machine Learning Engineer\n"
        "Mandatory Requirements: Python, Machine Learning, Scikit-learn, Docker\n"
        "Preferred Skills: PyTorch, FastAPI, AWS\n"
        "Experience Required: 2+ years\n"
        "Qualification Required: Bachelor's degree in Computer Science"
    )
    print(json.dumps(predict(sample_resume, sample_jd), indent=2))
