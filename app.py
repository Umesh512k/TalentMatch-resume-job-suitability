"""Responsive Streamlit Web Application for Candidate-Job Suitability Prediction."""

from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
from pypdf import PdfReader
import streamlit as st

from predict import predict
from src.feature_engineering import compute_structured_pair_signals
from src.preprocessing import clean_text

st.set_page_config(
    page_title="CampusPe | Candidate Suitability Platform",
    layout="wide",
    initial_sidebar_state="collapsed",
)

RESPONSIVE_CSS = """
<style>
    /* Global layout & responsive container */
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }

    /* Website Hero Header */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        color: #f8fafc;
        padding: 1.4rem 1.75rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        border: 1px solid #1e40af;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
    }
    .hero-title {
        font-size: clamp(1.35rem, 2.5vw, 1.95rem);
        font-weight: 700;
        margin: 0;
        line-height: 1.2;
        color: #ffffff;
    }
    .hero-subtitle {
        font-size: clamp(0.85rem, 1.3vw, 0.98rem);
        color: #cbd5e1;
        margin-top: 0.35rem;
        max-width: 720px;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.25);
        color: #e2e8f0;
        padding: 0.45rem 0.85rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        white-space: nowrap;
    }

    /* Responsive KPI Grid */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
        gap: 0.85rem;
        margin: 0.6rem 0 1rem 0;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.74rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 600;
    }
    .kpi-value {
        font-size: clamp(1.3rem, 2vw, 1.65rem);
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.2rem;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #475569;
        margin-top: 0.15rem;
    }

    /* Badges & Skill Pills */
    .badge-suitable {
        display: inline-block; padding: 0.32rem 0.85rem; border-radius: 999px;
        background-color: #dcfce7; color: #166534; font-weight: 600; font-size: 0.9rem;
        border: 1px solid #86efac;
    }
    .badge-partial {
        display: inline-block; padding: 0.32rem 0.85rem; border-radius: 999px;
        background-color: #fef3c7; color: #92400e; font-weight: 600; font-size: 0.9rem;
        border: 1px solid #fcd34d;
    }
    .badge-unsuitable {
        display: inline-block; padding: 0.32rem 0.85rem; border-radius: 999px;
        background-color: #fee2e2; color: #991b1b; font-weight: 600; font-size: 0.9rem;
        border: 1px solid #fca5a5;
    }
    .skill-wrap { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.4rem 0 0.8rem 0; }
    .skill-pill-match {
        padding: 0.25rem 0.7rem; border-radius: 999px;
        background-color: #eff6ff; color: #1d4ed8; font-size: 0.83rem; font-weight: 500;
        border: 1px solid #bfdbfe;
    }
    .skill-pill-missing {
        padding: 0.25rem 0.7rem; border-radius: 999px;
        background-color: #fff1f2; color: #be123c; font-size: 0.83rem; font-weight: 500;
        border: 1px solid #fecdd3;
    }

    /* Footer */
    .app-footer {
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #e2e8f0;
        color: #64748b;
        font-size: 0.8rem;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        gap: 0.5rem;
    }

    /* Mobile spacing adjustments */
    @media (max-width: 768px) {
        .block-container { padding-left: 0.85rem; padding-right: 0.85rem; padding-top: 0.8rem; }
        .hero-banner { padding: 1rem 1.1rem; }
        .kpi-grid { grid-template-columns: repeat(2, minmax(140px, 1fr)); }
    }
</style>
"""

PRESETS: Dict[str, Tuple[str, str]] = {
    "Strong Match (ML Engineer)": (
        "Ananya Iyer | Machine Learning & Python Developer\n"
        "Experience: 2.5 years of experience developing predictive models and REST APIs.\n"
        "Education: B.Tech in Computer Science and Engineering\n"
        "Technical Skills: Python, Pandas, NumPy, Scikit-learn, ML, SQL, Docker, Git, FastAPI\n"
        "Projects: Built churn prediction pipeline and deployed inference API with Docker.",
        "Job Title: Machine Learning Engineer\n"
        "Role Overview: Train, evaluate, and deploy NLP and tabular ML models.\n"
        "Mandatory Requirements: Python, Machine Learning, Scikit-learn, Docker, SQL\n"
        "Preferred Skills: PyTorch, AWS, MLOps, FastAPI\n"
        "Experience Required: 2+ years of relevant experience\n"
        "Qualification Required: Bachelor's degree in Computer Science or related field",
    ),
    "Missing Info (Partial / Unverified)": (
        "Rohan Verma | Data Analyst\n"
        "Technical Skills: SQL, Excel, Python, Pandas, Statistics, Power BI\n"
        "Projects: Built weekly KPI reporting dashboards and cleaned sales tables.",
        "Job Title: Data Analyst\n"
        "Mandatory Requirements: SQL, Excel, Data Visualization, Statistics\n"
        "Preferred Skills: Python, Tableau\n"
        "Experience Required: 2+ years\n"
        "Qualification Required: Bachelor's degree in CS, Math, or Economics",
    ),
    "Unseen Skills & Hybrid Role": (
        "Meera Nair | AI Platform Engineer\n"
        "Experience: 3 years of experience building data and agent workflows.\n"
        "Education: M.Tech in Artificial Intelligence\n"
        "Technical Skills: Python, Polars, DuckDB, LangGraph, Docker, Git, FastAPI",
        "Job Title: Production AI Systems Architect\n"
        "Mandatory Requirements: Python, LangGraph, DuckDB, Docker\n"
        "Preferred Skills: Polars, Kubernetes\n"
        "Experience Required: 2+ years\n"
        "Qualification Required: Bachelor's or Master's degree in CS",
    ),
    "Low Experience Mismatch (Java)": (
        "Karthik Reddy | Junior Software Intern\n"
        "Experience: 0.5 years internship experience\n"
        "Education: B.Tech in Information Technology\n"
        "Technical Skills: Java, Spring Boot, SQL, REST APIs, Git",
        "Job Title: Senior Java Developer\n"
        "Mandatory Requirements: Java, Spring Boot, SQL, REST APIs, Microservices\n"
        "Preferred Skills: Docker, Kubernetes, CI/CD\n"
        "Experience Required: 4+ years of relevant experience\n"
        "Qualification Required: Bachelor's degree in Computer Science",
    ),
}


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


@st.cache_data(show_spinner=False)
def _load_json_if_exists(path_str: str) -> Dict[str, Any] | None:
    p = Path(path_str)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _apply_preset(preset_name: str) -> None:
    r_txt, j_txt = PRESETS[preset_name]
    st.session_state["resume_text_area"] = r_txt
    st.session_state["jd_text_area"] = j_txt
    st.session_state.pop("last_prediction", None)


def _render_single_screener_tab() -> None:
    # Quick inline preset bar so users on mobile (collapsed sidebar) can load samples in one tap
    p_col1, p_col2, p_col3 = st.columns([2.4, 1, 0.8])
    with p_col1:
        inline_preset = st.selectbox(
            "Sample Hiring Scenarios",
            list(PRESETS.keys()),
            label_visibility="collapsed",
        )
    with p_col2:
        if st.button("Load Sample", width="stretch"):
            _apply_preset(inline_preset)
    with p_col3:
        if st.button("Clear Inputs", width="stretch"):
            st.session_state["resume_text_area"] = ""
            st.session_state["jd_text_area"] = ""
            st.session_state.pop("last_prediction", None)

    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        with st.container(border=True):
            st.subheader("1. Candidate Resume")
            uploaded_pdf = st.file_uploader(
                "Upload PDF Resume",
                type=["pdf"],
                help="Selectable PDF text is extracted locally via PyPDF.",
            )
            if uploaded_pdf is not None:
                extracted_pdf_text, pdf_error = extract_text_from_pdf(uploaded_pdf.getvalue())
                if pdf_error:
                    st.warning(pdf_error)
                else:
                    st.success(f"Loaded `{uploaded_pdf.name}` ({len(extracted_pdf_text)} chars).")
                    st.session_state["resume_text_area"] = extracted_pdf_text

            resume_text = st.text_area(
                "Resume Content (Editable Plain Text)",
                key="resume_text_area",
                height=240,
                placeholder="Paste candidate resume text here (skills, experience, education, projects)...",
            )

    with col_right:
        with st.container(border=True):
            st.subheader("2. Target Job Description")
            jd_text = st.text_area(
                "Job Description Content",
                key="jd_text_area",
                height=318,
                placeholder="Paste job title, mandatory requirements, preferred skills, experience, and qualification...",
            )

    analyze_clicked = st.button("Analyse Candidate Suitability", type="primary", width="stretch")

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
                st.error(f"Unexpected prediction error: {exc}")
                return

        st.session_state["last_prediction"] = result
        st.session_state["last_signals"] = signals

        history: List[Dict[str, Any]] = st.session_state.setdefault("eval_history", [])
        first_line = clean_text(resume_text).splitlines()[0][:45]
        jd_first_line = clean_text(jd_text).splitlines()[0][:45]
        history.insert(0, {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Candidate": first_line,
            "Target Role": jd_first_line,
            "Score": result["matching_score"],
            "Suitability": result["suitability"],
            "Matched Skills": len(result["matched_skills"]),
            "Missing Mandatory": len(result["missing_mandatory_requirements"]),
        })
        st.session_state["eval_history"] = history[:10]

    if "last_prediction" in st.session_state:
        result = st.session_state["last_prediction"]
        signals = st.session_state["last_signals"]
        feat = signals["features"]
        mand_total = max(1, len(signals["jd_requirements"]["mandatory_skills"]))

        st.divider()
        st.subheader("Candidate Evaluation Report")

        # Responsive CSS grid for KPI cards
        st.markdown(
            f"""
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Matching Score</div>
                    <div class="kpi-value">{result['matching_score']} / 100</div>
                    <div class="kpi-sub">Model probability index</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Suitability Tier</div>
                    <div style="margin-top:0.45rem;">{_suitability_badge_html(result['suitability'])}</div>
                    <div class="kpi-sub">Predicted classification</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Mandatory Skills</div>
                    <div class="kpi-value">{feat['mandatory_skill_coverage'] * 100:.0f}%</div>
                    <div class="kpi-sub">{len(signals['matched_mandatory_skills'])} of {mand_total} mandatory matched</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Overall Skill Match</div>
                    <div class="kpi-value">{feat['skill_coverage'] * 100:.0f}%</div>
                    <div class="kpi-sub">{len(result['matched_skills'])} JD skills matched</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(result["matching_score"] / 100.0)

        left_res, right_res = st.columns([1.15, 1], gap="large")
        with left_res:
            with st.container(border=True):
                st.markdown("**Skill Breakdown**")
                st.caption("Matched Skills")
                if result["matched_skills"]:
                    pills = "".join(f'<span class="skill-pill-match">{s}</span>' for s in result["matched_skills"])
                    st.markdown(f'<div class="skill-wrap">{pills}</div>', unsafe_allow_html=True)
                else:
                    st.info("No overlapping skills detected.")

                st.caption("Missing Mandatory Requirements")
                if result["missing_mandatory_requirements"]:
                    pills = "".join(
                        f'<span class="skill-pill-missing">{s}</span>'
                        for s in result["missing_mandatory_requirements"]
                    )
                    st.markdown(f'<div class="skill-wrap">{pills}</div>', unsafe_allow_html=True)
                else:
                    st.success("All detected mandatory requirements are covered.")

        with right_res:
            with st.container(border=True):
                st.markdown("**Alignment Breakdown (%)**")
                chart_df = pd.DataFrame({
                    "Dimension": [
                        "Matching Score",
                        "Mandatory Cov.",
                        "Overall Cov.",
                        "Optional Cov.",
                    ],
                    "Score (%)": [
                        float(result["matching_score"]),
                        round(feat["mandatory_skill_coverage"] * 100.0, 1),
                        round(feat["skill_coverage"] * 100.0, 1),
                        round(feat["optional_skill_coverage"] * 100.0, 1),
                    ],
                }).set_index("Dimension")
                st.bar_chart(chart_df, height=220)

        a1, a2 = st.columns(2, gap="large")
        with a1:
            with st.container(border=True):
                st.markdown("**Experience Assessment**")
                st.write(result["experience_assessment"])
        with a2:
            with st.container(border=True):
                st.markdown("**Qualification Assessment**")
                st.write(result["qualification_assessment"])

        with st.container(border=True):
            st.markdown("**Prediction Explanation**")
            st.info(result["prediction_explanation"])
            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "Download JSON Report",
                    data=json.dumps(result, indent=2),
                    file_name="suitability_prediction.json",
                    mime="application/json",
                    width="stretch",
                )
            with d2:
                summary_txt = (
                    f"Suitability: {result['suitability']} ({result['matching_score']}/100)\n"
                    f"Matched Skills: {', '.join(result['matched_skills']) or 'None'}\n"
                    f"Missing Mandatory: {', '.join(result['missing_mandatory_requirements']) or 'None'}\n"
                    f"Experience: {result['experience_assessment']}\n"
                    f"Qualification: {result['qualification_assessment']}\n\n"
                    f"Explanation: {result['prediction_explanation']}\n"
                )
                st.download_button(
                    "Download Text Summary",
                    data=summary_txt,
                    file_name="candidate_summary.txt",
                    mime="text/plain",
                    width="stretch",
                )

    if st.session_state.get("eval_history"):
        with st.expander("Recent Session Evaluations", expanded=False):
            st.dataframe(pd.DataFrame(st.session_state["eval_history"]), width="stretch", hide_index=True)


def _render_batch_screener_tab() -> None:
    st.markdown(
        "Upload multiple candidate PDF resumes (or compare built-in sample resumes) against a single "
        "job description to generate a ranked shortlist."
    )
    b1, b2 = st.columns([1.1, 1], gap="large")
    with b1:
        with st.container(border=True):
            st.subheader("Target Job Description")
            batch_jd = st.text_area(
                "Paste Job Description for Ranking",
                value=PRESETS["Strong Match (ML Engineer)"][1],
                height=220,
                key="batch_jd_area",
            )
    with b2:
        with st.container(border=True):
            st.subheader("Candidate Resumes")
            batch_pdfs = st.file_uploader(
                "Upload Multiple PDF Resumes",
                type=["pdf"],
                accept_multiple_files=True,
                key="batch_pdf_uploader",
            )
            use_sample_pool = st.checkbox(
                "Include built-in sample candidate pool (4 varied profiles) for demo ranking",
                value=True,
            )

    if st.button("Screen & Rank Candidates", type="primary", width="stretch"):
        if not clean_text(batch_jd):
            st.error("Please enter a target job description first.")
            return

        pool: List[Tuple[str, str]] = []
        if batch_pdfs:
            for f in batch_pdfs:
                txt, err = extract_text_from_pdf(f.getvalue())
                if err:
                    st.warning(f"Skipped `{f.name}`: {err}")
                else:
                    pool.append((f.name, txt))

        if use_sample_pool:
            for label, (res_txt, _) in PRESETS.items():
                pool.append((f"Sample: {label}", res_txt))

        if not pool:
            st.warning("Upload at least one readable PDF or enable the sample pool to rank candidates.")
            return

        rows = []
        with st.spinner(f"Scoring {len(pool)} candidate(s) with trained ML pipeline..."):
            for cand_name, cand_txt in pool:
                pred = predict(cand_txt, batch_jd)
                rows.append({
                    "Candidate": cand_name,
                    "Matching Score": pred["matching_score"],
                    "Suitability": pred["suitability"],
                    "Matched Skills": ", ".join(pred["matched_skills"]) or "None",
                    "Missing Mandatory": ", ".join(pred["missing_mandatory_requirements"]) or "None",
                    "Experience": pred["experience_assessment"],
                })

        ranked_df = pd.DataFrame(rows).sort_values("Matching Score", ascending=False).reset_index(drop=True)
        ranked_df.insert(0, "Rank", range(1, len(ranked_df) + 1))

        st.subheader("Ranked Candidate Shortlist")
        st.dataframe(ranked_df, width="stretch", hide_index=True)
        st.bar_chart(ranked_df.set_index("Candidate")[["Matching Score"]], height=240)
        st.download_button(
            "Export Ranked Shortlist (CSV)",
            data=ranked_df.to_csv(index=False),
            file_name="ranked_candidates.csv",
            mime="text/csv",
        )


def _render_analytics_tab() -> None:
    eval_summary = _load_json_if_exists("reports/evaluation_summary.json")
    model_meta = _load_json_if_exists("models/model_metadata.json")
    audit = _load_json_if_exists("data/processed/data_quality_audit.json")

    if not eval_summary or not model_meta:
        st.info("Training & evaluation reports not found yet. Run `python train.py` to populate analytics.")
        return

    winner = [r for r in eval_summary["comparison"] if r["key"] == eval_summary["selected_key"]][0]
    clean_n = audit["clean_rows"] if audit else (model_meta["train_rows"] + model_meta["test_rows"])

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Selected Model</div>
                <div class="kpi-value">{model_meta['selected_model_name']}</div>
                <div class="kpi-sub">Selected by 5-fold CV Macro F1</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Holdout Macro F1</div>
                <div class="kpi-value">{winner['test_macro_f1']:.4f}</div>
                <div class="kpi-sub">5-Fold CV: {winner['cv_macro_f1_mean']:.4f}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Holdout Accuracy</div>
                <div class="kpi-value">{winner['test_accuracy'] * 100:.2f}%</div>
                <div class="kpi-sub">Locked test set (n = {eval_summary['test_total']})</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Clean Dataset Size</div>
                <div class="kpi-value">{clean_n} pairs</div>
                <div class="kpi-sub">8 categories • 12 scenarios</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("**Model Comparison (CV vs Holdout Macro F1)**")
            comp_df = pd.DataFrame(eval_summary["comparison"])[
                ["name", "cv_macro_f1_mean", "test_macro_f1", "test_accuracy"]
            ].rename(columns={
                "name": "Model",
                "cv_macro_f1_mean": "5-Fold CV Macro F1",
                "test_macro_f1": "Holdout Macro F1",
                "test_accuracy": "Holdout Accuracy",
            })
            st.dataframe(comp_df, width="stretch", hide_index=True)
            st.bar_chart(comp_df.set_index("Model")[["5-Fold CV Macro F1", "Holdout Macro F1"]], height=240)

    with c2:
        with st.container(border=True):
            st.markdown("**Holdout Performance by Job Category**")
            cat_df = pd.DataFrame(eval_summary["category_metrics"]).sort_values("macro_f1", ascending=False)
            st.dataframe(cat_df, width="stretch", hide_index=True)
            st.bar_chart(cat_df.set_index("job_category")[["macro_f1", "accuracy"]], height=240)

    charts_dir = Path("assets/charts")
    with st.expander("View Saved EDA & Evaluation Charts", expanded=False):
        chart_files = sorted(charts_dir.glob("*.png"))
        if not chart_files:
            st.caption("No chart PNGs found in `assets/charts/`.")
        else:
            for i in range(0, len(chart_files), 2):
                cols = st.columns(2)
                for col, path in zip(cols, chart_files[i : i + 2]):
                    col.image(str(path), caption=path.stem.replace("_", " ").title(), width="stretch")


def main() -> None:
    st.markdown(RESPONSIVE_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero-banner">
            <div>
                <div class="hero-title">CampusPe TalentMatch AI</div>
                <div class="hero-subtitle">
                    Intelligent Candidate–Job Suitability Platform powered by TF-IDF, LSA, structured NLP extraction,
                    and a trained Random Forest pipeline — distinguishing missing information from confirmed mismatches.
                </div>
            </div>
            <div class="hero-pill">Offline ML Pipeline • Zero Paid APIs</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Quick Test Presets")
        selected_preset = st.selectbox("Choose Sample Scenario", list(PRESETS.keys()))
        if st.button("Load Selected Preset", width="stretch"):
            _apply_preset(selected_preset)

        st.divider()
        st.subheader("Scoring Policy")
        st.write(
            "- **0–100 Matching Index** derived from trained model probabilities.\n"
            "- **Missing vs. Mismatch:** Unstated experience or qualification is flagged as "
            "*unverified missing information*, never penalized as a confirmed failure."
        )

    tab_eval, tab_batch, tab_analytics = st.tabs([
        "Candidate Evaluator",
        "Batch Shortlist Ranking",
        "Model & Dataset Analytics",
    ])
    with tab_eval:
        _render_single_screener_tab()
    with tab_batch:
        _render_batch_screener_tab()
    with tab_analytics:
        _render_analytics_tab()

    st.markdown(
        """
        <div class="app-footer">
            <span>CampusPe AI/ML Internship Assignment • Reproducible Scikit-learn Pipeline</span>
            <span>Note: Trained on synthetic benchmark data; predictions serve as decision support.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
