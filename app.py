"""Streamlit web application for Resume & Job Description Suitability Prediction."""

from __future__ import annotations

import io
from typing import Tuple

import pandas as pd
from pypdf import PdfReader
import streamlit as st

from predict import predict
from src.feature_engineering import compute_structured_pair_signals
from src.preprocessing import clean_text

st.set_page_config(
    page_title="CampusPe | Resume & Job Suitability Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.8rem; padding-bottom: 2rem; max-width: 1120px; }
    .badge-suitable {
        display: inline-block; padding: 0.35rem 0.9rem; border-radius: 6px;
        background-color: #e8f5e9; color: #1b5e20; font-weight: 600; border: 1px solid #a5d6a7;
    }
    .badge-partial {
        display: inline-block; padding: 0.35rem 0.9rem; border-radius: 6px;
        background-color: #fff3e0; color: #e65100; font-weight: 600; border: 1px solid #ffcc80;
    }
    .badge-unsuitable {
        display: inline-block; padding: 0.35rem 0.9rem; border-radius: 6px;
        background-color: #ffebee; color: #b71c1c; font-weight: 600; border: 1px solid #ef9a9a;
    }
    .skill-pill-match {
        display: inline-block; margin: 0.2rem 0.3rem 0.2rem 0; padding: 0.25rem 0.65rem;
        border-radius: 999px; background-color: #e3f2fd; color: #0d47a1; font-size: 0.85rem;
        border: 1px solid #bbdefb;
    }
    .skill-pill-missing {
        display: inline-block; margin: 0.2rem 0.3rem 0.2rem 0; padding: 0.25rem 0.65rem;
        border-radius: 999px; background-color: #fce4ec; color: #880e4f; font-size: 0.85rem;
        border: 1px solid #f8bbd0;
    }
</style>
"""

SAMPLE_RESUME = (
    "Ananya Iyer | Machine Learning & Python Developer\n"
    "Experience: 2.5 years of experience developing predictive models and REST APIs.\n"
    "Education: B.Tech in Computer Science and Engineering\n"
    "Technical Skills: Python, Pandas, NumPy, Scikit-learn, ML, SQL, Docker, Git, FastAPI\n"
    "Projects: Built churn prediction pipeline and deployed inference API with Docker."
)

SAMPLE_JD = (
    "Job Title: Machine Learning Engineer\n"
    "Role Overview: Train, evaluate, and deploy NLP and tabular ML models.\n"
    "Mandatory Requirements: Python, Machine Learning, Scikit-learn, Docker, SQL\n"
    "Preferred Skills: PyTorch, AWS, MLOps, FastAPI\n"
    "Experience Required: 2+ years of relevant experience\n"
    "Qualification Required: Bachelor's degree in Computer Science or related field"
)


def extract_text_from_pdf(uploaded_bytes: bytes) -> Tuple[str, str | None]:
    """Extract text from PDF bytes safely, returning (text, error_message)."""
    try:
        reader = PdfReader(io.BytesIO(uploaded_bytes))
        pages = []
        for page in reader.pages:
            content = page.extract_text() or ""
            if content.strip():
                pages.append(content)
        extracted = clean_text("\n".join(pages))
        if not extracted:
            return "", (
                "No selectable text could be extracted from this PDF "
                "(it may be a scanned image PDF or empty). Please paste the resume text below."
            )
        return extracted, None
    except Exception as exc:
        return "", f"Could not read the uploaded PDF file ({exc}). Please verify the file or paste text."


def _suitability_badge_html(label: str) -> str:
    if label == "Suitable":
        cls = "badge-suitable"
    elif label == "Partially Suitable":
        cls = "badge-partial"
    else:
        cls = "badge-unsuitable"
    return f'<span class="{cls}">{label}</span>'


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.title("Candidate–Job Suitability Analytics")
    st.caption(
        "Evaluates resume and job description alignment using a trained TF-IDF + structured NLP "
        "machine learning pipeline. Distinguishes missing resume information from confirmed mismatches."
    )

    with st.sidebar:
        st.header("How Scoring Works")
        st.write(
            "The **Matching Score (0–100)** is a model-derived index computed from the trained "
            "classifier's predicted probabilities across *Suitable*, *Partially Suitable*, and "
            "*Unsuitable*, aligned with mandatory skill coverage, experience fit, qualification "
            "compatibility, and TF-IDF semantic similarity."
        )
        st.divider()
        if st.button("Load Sample Candidate & JD", use_container_width=True):
            st.session_state["resume_text_area"] = SAMPLE_RESUME
            st.session_state["jd_text_area"] = SAMPLE_JD

    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        st.subheader("1. Candidate Resume")
        uploaded_pdf = st.file_uploader(
            "Upload Resume (PDF)",
            type=["pdf"],
            help="Text will be extracted automatically using PyPDF.",
        )
        pdf_error = None
        extracted_pdf_text = ""
        if uploaded_pdf is not None:
            extracted_pdf_text, pdf_error = extract_text_from_pdf(uploaded_pdf.getvalue())
            if pdf_error:
                st.warning(pdf_error)
            else:
                st.success(f"Extracted {len(extracted_pdf_text)} characters from `{uploaded_pdf.name}`.")
                st.session_state["resume_text_area"] = extracted_pdf_text

        resume_text = st.text_area(
            "Or Paste / Edit Resume Text",
            key="resume_text_area",
            height=240,
            placeholder="Paste candidate resume text here (skills, experience, education, projects)...",
        )

    with col_right:
        st.subheader("2. Target Job Description")
        jd_text = st.text_area(
            "Paste Job Description",
            key="jd_text_area",
            height=320,
            placeholder="Paste job title, mandatory requirements, preferred skills, experience, and qualification...",
        )

    analyze_clicked = st.button("Analyse Suitability", type="primary", use_container_width=True)

    if analyze_clicked:
        if not clean_text(resume_text):
            st.error("Please upload a readable PDF resume or paste resume text before analysing.")
            return
        if not clean_text(jd_text):
            st.error("Please enter a job description before analysing.")
            return

        with st.spinner("Evaluating skills, experience, qualification, and contextual relevance..."):
            try:
                result = predict(resume_text, jd_text)
                signals = compute_structured_pair_signals(resume_text, jd_text)
            except FileNotFoundError as exc:
                st.error(str(exc))
                return
            except Exception as exc:
                st.error(f"An unexpected error occurred during prediction: {exc}")
                return

        st.divider()
        st.subheader("Prediction Results")

        m1, m2, m3 = st.columns([1.2, 1.3, 1.5])
        with m1:
            st.metric("Matching Score", f"{result['matching_score']} / 100")
            st.progress(result["matching_score"] / 100.0)
        with m2:
            st.markdown("**Suitability Classification**")
            st.markdown(_suitability_badge_html(result["suitability"]), unsafe_allow_html=True)
        with m3:
            mand_cov = signals["features"]["mandatory_skill_coverage"] * 100.0
            overall_cov = signals["features"]["skill_coverage"] * 100.0
            st.metric("Mandatory Skill Coverage", f"{mand_cov:.0f}%")
            st.caption(f"Overall JD skill coverage: {overall_cov:.0f}%")

        c_skills, c_missing = st.columns(2, gap="large")
        with c_skills:
            st.markdown("**Matched Skills**")
            if result["matched_skills"]:
                pills = "".join(
                    f'<span class="skill-pill-match">{s}</span>' for s in result["matched_skills"]
                )
                st.markdown(pills, unsafe_allow_html=True)
            else:
                st.info("No overlapping skills detected.")

        with c_missing:
            st.markdown("**Missing Mandatory Requirements**")
            if result["missing_mandatory_requirements"]:
                pills = "".join(
                    f'<span class="skill-pill-missing">{s}</span>'
                    for s in result["missing_mandatory_requirements"]
                )
                st.markdown(pills, unsafe_allow_html=True)
            else:
                st.success("No missing mandatory requirements detected.")

        c_exp, c_qual = st.columns(2, gap="large")
        with c_exp:
            st.markdown("**Experience Assessment**")
            st.write(result["experience_assessment"])
        with c_qual:
            st.markdown("**Qualification Assessment**")
            st.write(result["qualification_assessment"])

        st.markdown("**Prediction Explanation**")
        st.info(result["prediction_explanation"])

        chart_df = pd.DataFrame({
            "Dimension": [
                "Mandatory Skill Coverage (%)",
                "Overall Skill Coverage (%)",
                "Matching Score (/100)",
            ],
            "Score": [
                round(signals["features"]["mandatory_skill_coverage"] * 100.0, 1),
                round(signals["features"]["skill_coverage"] * 100.0, 1),
                float(result["matching_score"]),
            ],
        }).set_index("Dimension")
        st.bar_chart(chart_df, height=220)


if __name__ == "__main__":
    main()
