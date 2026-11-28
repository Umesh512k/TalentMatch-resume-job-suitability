"""Tests for predict(resume, job_description) API, JSON schema, and edge cases."""

from __future__ import annotations

import json

from predict import predict

REQUIRED_KEYS = {
    "matching_score",
    "suitability",
    "matched_skills",
    "missing_mandatory_requirements",
    "experience_assessment",
    "qualification_assessment",
    "prediction_explanation",
}


def test_predict_returns_valid_json_schema_for_strong_match() -> None:
    resume = (
        "Aarav Sharma | Senior Python Developer\n"
        "Experience: 4 years of experience building REST APIs and SQL backends.\n"
        "Education: B.Tech in Computer Science\n"
        "Skills: Python, SQL, REST APIs, Git, Django, Docker"
    )
    jd = (
        "Job Title: Python Developer\n"
        "Mandatory Requirements: Python, SQL, REST APIs, Git\n"
        "Preferred Skills: Django, Docker\n"
        "Experience Required: 3+ years\n"
        "Qualification Required: Bachelor's degree in Computer Science"
    )
    res = predict(resume, jd)
    assert set(res.keys()) == REQUIRED_KEYS
    serialized = json.dumps(res)
    assert isinstance(serialized, str)
    assert 0 <= res["matching_score"] <= 100
    assert res["suitability"] == "Suitable"
    assert res["matching_score"] >= 70
    assert "Python" in res["matched_skills"]
    assert res["missing_mandatory_requirements"] == []


def test_predict_handles_empty_and_short_inputs_gracefully() -> None:
    empty_res = predict("", "Python Developer needed with SQL")
    assert set(empty_res.keys()) == REQUIRED_KEYS
    assert empty_res["matching_score"] == 0
    assert empty_res["suitability"] == "Unsuitable"
    json.dumps(empty_res)

    empty_jd = predict("Python Developer with 3 years experience", "   ")
    assert set(empty_jd.keys()) == REQUIRED_KEYS
    assert empty_jd["matching_score"] == 0
    json.dumps(empty_jd)

    short_res = predict("Python SQL", "Need Python SQL developer")
    assert set(short_res.keys()) == REQUIRED_KEYS
    assert "very short" in short_res["prediction_explanation"].lower()
    json.dumps(short_res)


def test_predict_handles_unseen_skills_and_unseen_job_roles() -> None:
    resume = (
        "Meera Nair | Applied AI Systems Engineer\n"
        "Experience: 3 years of experience.\n"
        "Education: M.Tech in Artificial Intelligence\n"
        "Skills: Python, Polars, DuckDB, LangGraph, Docker, Git"
    )
    jd = (
        "Job Title: Generative Workflow Platform Architect\n"
        "Mandatory Requirements: Python, LangGraph, DuckDB, Docker\n"
        "Experience Required: 2+ years\n"
        "Qualification Required: Bachelor's degree in CS"
    )
    res = predict(resume, jd)
    assert set(res.keys()) == REQUIRED_KEYS
    assert "LangGraph" in res["matched_skills"]
    assert "DuckDB" in res["matched_skills"]
    assert res["suitability"] in {"Suitable", "Partially Suitable", "Unsuitable"}
    json.dumps(res)


def test_predict_distinguishes_missing_info_from_confirmed_mismatch() -> None:
    jd = (
        "Job Title: Data Scientist\n"
        "Mandatory Requirements: Python, Pandas, Scikit-learn, SQL\n"
        "Experience Required: 3+ years\n"
        "Qualification Required: Bachelor's degree in Computer Science"
    )
    missing_info_resume = (
        "Candidate Profile\n"
        "Skills: Python, Pandas, Scikit-learn, SQL, Git"
    )
    low_exp_resume = (
        "Candidate Profile\n"
        "Experience: 0.5 years of internship experience\n"
        "Education: Diploma in IT\n"
        "Skills: Python, Pandas, Scikit-learn, SQL, Git"
    )

    res_missing = predict(missing_info_resume, jd)
    res_low_exp = predict(low_exp_resume, jd)

    assert "missing information" in res_missing["experience_assessment"].lower()
    assert "missing information" in res_missing["qualification_assessment"].lower()
    assert "confirmed gap" in res_low_exp["experience_assessment"].lower()
    assert "below preferred qualification" in res_low_exp["qualification_assessment"].lower()
