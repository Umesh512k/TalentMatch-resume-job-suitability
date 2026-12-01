"""Unit tests for data preparation, text preprocessing, and alias normalization."""

from __future__ import annotations

import pandas as pd

from src.preprocessing import (
    clean_text,
    extract_education,
    extract_experience_years,
    extract_jd_requirements,
    extract_resume_profile,
    extract_skills,
    validate_resume_document,
)


def test_clean_dataset_loads_and_has_expected_schema() -> None:
    df = pd.read_csv("data/processed/resumes_jobs_clean.csv")
    assert len(df) >= 1500
    expected_cols = {
        "pair_id",
        "job_category",
        "job_title",
        "scenario_tag",
        "resume_text",
        "job_description",
        "suitability_label",
    }
    assert expected_cols.issubset(set(df.columns))
    assert df["resume_text"].isna().sum() == 0
    assert df["job_description"].isna().sum() == 0
    assert df.duplicated(subset=["resume_text", "job_description"]).sum() == 0


def test_skill_alias_normalization_and_boundary_safety() -> None:
    text = "Skills: ML, NLP, JS, sklearn, Postgres, k8s, HTML5"
    skills = extract_skills(text)
    assert "Machine Learning" in skills
    assert "Natural Language Processing" in skills
    assert "JavaScript" in skills
    assert "Scikit-learn" in skills
    assert "SQL" in skills
    assert "Kubernetes" in skills
    assert "HTML/CSS" in skills

    # Ensure 'ml' inside 'html' does NOT falsely trigger Machine Learning
    html_only = extract_skills("Worked with HTML templates and styling.")
    assert "Machine Learning" not in html_only
    assert "HTML/CSS" in html_only


def test_unknown_skills_extracted_without_crashing() -> None:
    text = "Technical Skills: Python, Polars, DuckDB, LangGraph"
    skills = extract_skills(text, include_unlisted=True)
    assert "Python" in skills
    assert "Polars" in skills
    assert "DuckDB" in skills
    assert "LangGraph" in skills


def test_missing_experience_distinguished_from_zero_years() -> None:
    missing_exp = extract_experience_years("Skills: Python, SQL. B.Tech in CS.")
    fresher_exp = extract_experience_years("Fresher graduate seeking Python role.")
    numeric_exp = extract_experience_years("Over 3.5 years of industry experience.")
    months_exp = extract_experience_years("18 months of work experience in data.")

    assert missing_exp is None
    assert fresher_exp == 0.0
    assert numeric_exp == 3.5
    assert months_exp == 1.5


def test_education_extraction_handles_missing_and_non_tech() -> None:
    rank_none, label_none, rel_none = extract_education("Python developer with 3 years experience.")
    assert rank_none == -1 and label_none == "Unknown" and rel_none is None

    rank_btech, label_btech, rel_btech = extract_education("Education: B.Tech in Computer Science")
    assert rank_btech == 2 and label_btech == "Bachelors" and rel_btech is True

    rank_hist, label_hist, rel_hist = extract_education("B.A. in History")
    assert rank_hist == 2 and label_hist == "Bachelors" and rel_hist is False


def test_jd_mandatory_vs_optional_separation() -> None:
    jd = (
        "Job Title: Data Scientist\n"
        "Mandatory Requirements: Python, SQL, Scikit-learn\n"
        "Good to Have / Preferred Skills: PyTorch, AWS\n"
        "Experience Required: 2+ years"
    )
    parsed = extract_jd_requirements(jd)
    assert set(["Python", "SQL", "Scikit-learn"]).issubset(set(parsed["mandatory_skills"]))
    assert "PyTorch" in parsed["optional_skills"]
    assert "AWS" in parsed["optional_skills"]
    assert parsed["required_experience_years"] == 2.0


def test_clean_text_handles_none_and_whitespace() -> None:
    assert clean_text(None) == ""
    assert clean_text("  Python\t\tDeveloper \r\n\r\n\r\nSQL ") == "Python Developer \n\nSQL"


def test_validate_resume_document_distinguishes_resumes_from_non_resumes() -> None:
    ok_res, _ = validate_resume_document(
        "Umesh C K\nEmail: umesh@example.com\nExperience: 2 years as Python Developer\n"
        "Education: B.Tech in Computer Science\nTechnical Skills: Python, SQL, Scikit-learn, Docker"
    )
    assert ok_res is True

    ok_short, _ = validate_resume_document("Python Developer with 3 years experience in SQL and Docker")
    assert ok_short is True

    ok_invoice, reason_inv = validate_resume_document(
        "TAX INVOICE #INV-4092\nBilling Address: Bangalore\nSubtotal: $420.00\nGrand Total: $495.60\nPayment Due: Net 15"
    )
    assert ok_invoice is False
    assert "invoice" in reason_inv.lower() or "financial" in reason_inv.lower()

    ok_assign, reason_assign = validate_resume_document(
        "Assignment 2 - Submission Guidelines\nQuestion 1 (Maximum Marks: 25): Answer all questions.\n"
        "Grading Rubric: Code quality and Critical Thinking Questions due date Friday."
    )
    assert ok_assign is False
    assert "assignment" in reason_assign.lower() or "course" in reason_assign.lower()

    ok_jd, reason_jd = validate_resume_document(
        "Job Title: Machine Learning Engineer\nRole Overview: Build models.\n"
        "Mandatory Requirements: Python, SQL\nPreferred Skills: Docker\nExperience Required: 3+ years"
    )
    assert ok_jd is False
    assert "job description" in reason_jd.lower()
