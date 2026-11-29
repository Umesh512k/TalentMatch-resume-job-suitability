"""CampusPe TalentMatch — Professional Responsive Recruitment Analytics Web App."""

from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import altair as alt
import pandas as pd
from pypdf import PdfReader
import streamlit as st

from predict import predict
from src.feature_engineering import compute_structured_pair_signals
from src.preprocessing import clean_text

st.set_page_config(
    page_title="CampusPe TalentMatch | AI Suitability Platform",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent


def _get_theme_tokens(dark_mode: bool) -> Dict[str, str]:
    if dark_mode:
        return {
            "mode": "dark",
            "bg": "#070b14",
            "surface": "#0f172a",
            "surface_alt": "#1e293b",
            "surface_elevated": "#162033",
            "border": "#263449",
            "text": "#f8fafc",
            "text_muted": "#94a3b8",
            "primary": "#6366f1",
            "primary_hover": "#4f46e5",
            "primary_grad": "linear-gradient(135deg, #4f46e5 0%, #2563eb 100%)",
            "hero_grad": "linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #1d4ed8 100%)",
            "hero_border": "#312e81",
            "accent_soft": "rgba(99, 102, 241, 0.18)",
            "accent_border": "rgba(129, 140, 248, 0.4)",
            "accent_text": "#a5b4fc",
            "ring_track": "#1e293b",
            "suit_bg": "rgba(16, 185, 129, 0.16)",
            "suit_fg": "#6ee7b7",
            "suit_bd": "rgba(16, 185, 129, 0.42)",
            "part_bg": "rgba(245, 158, 11, 0.16)",
            "part_fg": "#fcd34d",
            "part_bd": "rgba(245, 158, 11, 0.42)",
            "unsuit_bg": "rgba(239, 68, 68, 0.16)",
            "unsuit_fg": "#fca5a5",
            "unsuit_bd": "rgba(239, 68, 68, 0.42)",
            "miss_bg": "rgba(244, 63, 94, 0.16)",
            "miss_fg": "#fda4af",
            "miss_bd": "rgba(244, 63, 94, 0.4)",
            "shadow": "0 8px 24px rgba(0, 0, 0, 0.4)",
            "chart_grid": "#1e293b",
        }
    return {
        "mode": "light",
        "bg": "#f1f5f9",
        "surface": "#ffffff",
        "surface_alt": "#f8fafc",
        "surface_elevated": "#ffffff",
        "border": "#dbe3ee",
        "text": "#0f172a",
        "text_muted": "#475569",
        "primary": "#4f46e5",
        "primary_hover": "#4338ca",
        "primary_grad": "linear-gradient(135deg, #4f46e5 0%, #2563eb 100%)",
        "hero_grad": "linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #4338ca 100%)",
        "hero_border": "#1e40af",
        "accent_soft": "#eef2ff",
        "accent_border": "#c7d2fe",
        "accent_text": "#4338ca",
        "ring_track": "#e2e8f0",
        "suit_bg": "#ecfdf5",
        "suit_fg": "#047857",
        "suit_bd": "#6ee7b7",
        "part_bg": "#fffbeb",
        "part_fg": "#b45309",
        "part_bd": "#fcd34d",
        "unsuit_bg": "#fef2f2",
        "unsuit_fg": "#b91c1c",
        "unsuit_bd": "#fca5a5",
        "miss_bg": "#fff1f2",
        "miss_fg": "#be123c",
        "miss_bd": "#fecdd3",
        "shadow": "0 4px 16px rgba(15, 23, 42, 0.06)",
        "chart_grid": "#e2e8f0",
    }


def _build_css(t: Dict[str, str]) -> str:
    return f"""
<style>
    /* Global canvas & typography */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
        background-color: {t["bg"]};
        color: {t["text"]};
    }}
    [data-testid="stSidebar"] {{
        background-color: {t["surface"]};
        border-right: 1px solid {t["border"]};
    }}
    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    .stApp p, .stApp label, .stApp .stMarkdown {{
        color: {t["text"]};
    }}
    .stApp code {{
        background-color: {t["surface_alt"]} !important;
        color: {t["accent_text"]} !important;
        border: 1px solid {t["border"]};
        padding: 0.1rem 0.38rem;
        border-radius: 6px;
        font-size: 0.82em;
    }}
    .stCaption, [data-testid="stCaptionContainer"] p {{
        color: {t["text_muted"]} !important;
    }}
    /* Sidebar collapse/expand arrows & header toolbar icons */
    [data-testid="stHeader"],
    [data-testid="stHeader"] > div {{
        background-color: transparent !important;
    }}
    [data-testid="stHeader"] button,
    [data-testid="stHeader"] span,
    [data-testid="stHeader"] svg,
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stSidebarCollapseButton"] span,
    [data-testid="stSidebarCollapseButton"] svg,
    [data-testid="stExpandSidebarButton"] button,
    [data-testid="stExpandSidebarButton"] span,
    [data-testid="stExpandSidebarButton"] svg,
    [data-testid="collapsedControl"] button,
    [data-testid="collapsedControl"] span,
    [data-testid="collapsedControl"] svg,
    [data-testid="stIconMaterial"] {{
        color: {t["text"]} !important;
        fill: {t["text"]} !important;
    }}
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stExpandSidebarButton"] button,
    [data-testid="collapsedControl"] button {{
        background-color: {t["surface_alt"]} !important;
        border: 1px solid {t["border"]} !important;
        border-radius: 8px !important;
    }}

    /* Streamlit Alerts (error / info / warning / success) */
    [data-testid="stAlert"],
    [data-testid="stAlert"] > div,
    [data-testid="stAlertContainer"],
    [data-testid="stAlertContainer"] > div,
    [data-testid="stAlertContentError"],
    [data-testid="stAlertContentInfo"],
    [data-testid="stAlertContentWarning"],
    [data-testid="stAlertContentSuccess"],
    [role="alert"],
    [role="alert"] > div,
    [data-baseweb="notification"] {{
        background-color: {t["surface_alt"]} !important;
        color: {t["text"]} !important;
        border-color: {t["border"]} !important;
        border-radius: 10px !important;
    }}
    [data-testid="stAlert"] *,
    [data-testid="stAlertContainer"] *,
    [role="alert"] *,
    [data-baseweb="notification"] * {{
        color: {t["text"]} !important;
    }}
    [data-testid="stAlertContentError"] {{
        border-left: 4px solid #ef4444 !important;
    }}
    [data-testid="stAlertContentWarning"] {{
        border-left: 4px solid #f59e0b !important;
    }}
    [data-testid="stAlertContentSuccess"] {{
        border-left: 4px solid #10b981 !important;
    }}
    [data-testid="stAlertContentInfo"] {{
        border-left: 4px solid {t["primary"]} !important;
    }}
    .block-container {{
        padding-top: 2.4rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }}
    #MainMenu {{ visibility: hidden; }}
    footer {{ visibility: hidden; }}
    [data-testid="stAppDeployButton"], .stAppDeployButton {{ display: none; }}

    /* Top utility strip */
    .theme-strip {{
        display: flex;
        justify-content: flex-end;
        align-items: center;
        margin-bottom: 0.2rem;
    }}

    /* Elevated cards & form inputs */
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: {t["surface"]};
        border: 1px solid {t["border"]} !important;
        border-radius: 14px !important;
        box-shadow: {t["shadow"]};
    }}
    textarea, input, [data-baseweb="textarea"] textarea, [data-baseweb="input"] input {{
        background-color: {t["surface_alt"]} !important;
        color: {t["text"]} !important;
        border: 1px solid {t["border"]} !important;
        border-radius: 10px !important;
        caret-color: {t["text"]} !important;
    }}
    textarea::placeholder, input::placeholder {{
        color: {t["text_muted"]} !important;
        opacity: 0.85 !important;
    }}
    textarea:focus, input:focus {{
        border-color: {t["primary"]} !important;
        box-shadow: 0 0 0 2px {t["accent_soft"]} !important;
    }}
    [data-baseweb="select"],
    [data-baseweb="select"] div,
    [data-baseweb="select"] span,
    [data-baseweb="select"] input {{
        background-color: {t["surface_alt"]} !important;
        color: {t["text"]} !important;
    }}
    [data-baseweb="select"] > div {{
        border: 1px solid {t["border"]} !important;
        border-radius: 10px !important;
        overflow: hidden !important;
    }}
    [data-baseweb="select"] svg {{
        fill: {t["text"]} !important;
        color: {t["text"]} !important;
    }}
    [role="listbox"], [data-baseweb="popover"], [data-baseweb="popover"] > div {{
        background-color: {t["surface"]} !important;
        color: {t["text"]} !important;
        border: 1px solid {t["border"]} !important;
    }}
    [role="option"], [role="option"] * {{
        background-color: {t["surface"]} !important;
        color: {t["text"]} !important;
    }}
    [role="option"]:hover, [role="option"]:hover * {{
        background-color: {t["accent_soft"]} !important;
    }}
    [data-testid="stFileUploaderDropzone"] {{
        background-color: {t["surface_alt"]} !important;
        border: 1.5px dashed {t["accent_border"]} !important;
        color: {t["text"]} !important;
        border-radius: 12px !important;
    }}
    [data-testid="stFileUploaderDropzone"] * {{
        color: {t["text"]} !important;
    }}
    [data-testid="stFileUploaderDropzone"] button {{
        background-color: {t["surface"]} !important;
        color: {t["text"]} !important;
        border: 1px solid {t["border"]} !important;
    }}

    /* Buttons */
    button[kind="secondary"],
    [data-testid="stBaseButton-secondary"],
    [data-testid="stDownloadButton"] button {{
        background-color: {t["surface_alt"]} !important;
        color: {t["text"]} !important;
        border: 1px solid {t["border"]} !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.15s ease;
    }}
    button[kind="secondary"]:hover,
    [data-testid="stBaseButton-secondary"]:hover,
    [data-testid="stDownloadButton"] button:hover {{
        border-color: {t["primary"]} !important;
        color: {t["accent_text"]} !important;
        background-color: {t["accent_soft"]} !important;
    }}
    button[kind="primary"],
    [data-testid="stBaseButton-primary"] {{
        background: {t["primary_grad"]} !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.62rem 1.25rem !important;
        box-shadow: 0 4px 14px rgba(79, 70, 229, 0.32) !important;
    }}
    button[kind="primary"]:hover,
    [data-testid="stBaseButton-primary"]:hover {{
        filter: brightness(1.06);
    }}

    /* Modern pill navigation tabs */
    [data-baseweb="tab-list"] {{
        background: {t["surface"]};
        border: 1px solid {t["border"]};
        border-radius: 12px;
        padding: 0.35rem;
        gap: 0.35rem;
        margin-bottom: 1rem;
        box-shadow: {t["shadow"]};
    }}
    [data-baseweb="tab"] {{
        color: {t["text_muted"]} !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        padding: 0.5rem 1.05rem !important;
        border-bottom: none !important;
    }}
    [aria-selected="true"][data-baseweb="tab"] {{
        background: {t["primary_grad"]} !important;
        color: #ffffff !important;
    }}
    [data-baseweb="tab-highlight"] {{
        display: none !important;
    }}

    [data-testid="stExpander"],
    [data-testid="stExpander"] details,
    [data-testid="stExpander"] summary {{
        background-color: {t["surface"]} !important;
        color: {t["text"]} !important;
        border-color: {t["border"]} !important;
        border-radius: 12px !important;
    }}
    [data-testid="stExpander"] summary svg {{
        fill: {t["text"]} !important;
        color: {t["text"]} !important;
    }}

    /* Hero Website Banner */
    .hero-banner {{
        background: {t["hero_grad"]};
        border: 1px solid {t["hero_border"]};
        border-radius: 14px;
        padding: 0.95rem 1.35rem;
        margin-bottom: 0.65rem;
        box-shadow: 0 8px 22px rgba(15, 23, 42, 0.16);
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
    }}
    .hero-left {{
        display: flex;
        align-items: center;
        gap: 1rem;
    }}
    .hero-logo {{
        width: 46px;
        height: 46px;
        border-radius: 12px;
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #ffffff;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 1.05rem;
        flex-shrink: 0;
    }}
    .hero-title {{
        font-size: clamp(1.25rem, 2.2vw, 1.7rem);
        font-weight: 700;
        color: #ffffff !important;
        letter-spacing: -0.02em;
        margin: 0;
        line-height: 1.2;
    }}
    .hero-sub {{
        font-size: 0.88rem;
        color: #cbd5e1 !important;
        margin-top: 0.25rem;
    }}
    .hero-badges {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }}
    .hero-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.24);
        color: #f8fafc !important;
        padding: 0.36rem 0.8rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        white-space: nowrap;
    }}
    .status-dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #34d399;
        display: inline-block;
    }}

    /* 3-Step Guided Workflow Strip */
    .steps-bar {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.7rem;
        margin-bottom: 0.9rem;
    }}
    .step-item {{
        background: {t["surface"]};
        border: 1px solid {t["border"]};
        border-radius: 12px;
        padding: 0.65rem 0.95rem;
        font-size: 0.83rem;
        color: {t["text"]};
        display: flex;
        align-items: center;
        gap: 0.65rem;
        box-shadow: {t["shadow"]};
    }}
    .step-num {{
        width: 24px;
        height: 24px;
        border-radius: 50%;
        background: {t["primary_grad"]};
        color: #ffffff;
        font-size: 0.75rem;
        font-weight: 700;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }}

    /* Section tag */
    .card-header-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.4rem;
    }}
    .card-tag {{
        background: {t["accent_soft"]};
        color: {t["accent_text"]};
        border: 1px solid {t["accent_border"]};
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
    }}

    /* Executive Result Card */
    .result-hero {{
        background: {t["surface"]};
        border: 1px solid {t["border"]};
        border-top: 4px solid {t["primary"]};
        border-radius: 14px;
        padding: 1.3rem 1.5rem;
        margin: 0.85rem 0 1rem 0;
        box-shadow: {t["shadow"]};
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 1.5rem;
    }}
    .score-ring-wrap {{
        display: flex;
        align-items: center;
        gap: 1rem;
        min-width: 220px;
    }}
    .result-meta {{
        flex: 1;
        min-width: 240px;
    }}
    .meta-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 0.75rem;
    }}
    .mini-stat {{
        background: {t["surface_alt"]};
        border: 1px solid {t["border"]};
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
    }}
    .mini-stat-label {{
        font-size: 0.72rem;
        color: {t["text_muted"]};
        text-transform: uppercase;
        letter-spacing: 0.04em;
        font-weight: 600;
    }}
    .mini-stat-val {{
        font-size: 1.05rem;
        font-weight: 700;
        color: {t["text"]};
        margin-top: 0.18rem;
    }}

    /* KPI Grid */
    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
        gap: 0.85rem;
        margin: 0.5rem 0 1.1rem 0;
    }}
    .kpi-card {{
        background: {t["surface"]};
        border: 1px solid {t["border"]};
        border-top: 3px solid {t["primary"]};
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: {t["shadow"]};
    }}
    .kpi-label {{
        font-size: 0.73rem;
        color: {t["text_muted"]};
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 600;
    }}
    .kpi-value {{
        font-size: clamp(1.28rem, 2vw, 1.58rem);
        font-weight: 700;
        color: {t["text"]};
        margin-top: 0.2rem;
    }}
    .kpi-sub {{
        font-size: 0.8rem;
        color: {t["text_muted"]};
        margin-top: 0.15rem;
    }}

    /* Badges & Skill Pills */
    .badge-suitable {{
        display: inline-block; padding: 0.32rem 0.9rem; border-radius: 999px;
        background-color: {t["suit_bg"]}; color: {t["suit_fg"]}; font-weight: 600; font-size: 0.88rem;
        border: 1px solid {t["suit_bd"]};
    }}
    .badge-partial {{
        display: inline-block; padding: 0.32rem 0.9rem; border-radius: 999px;
        background-color: {t["part_bg"]}; color: {t["part_fg"]}; font-weight: 600; font-size: 0.88rem;
        border: 1px solid {t["part_bd"]};
    }}
    .badge-unsuitable {{
        display: inline-block; padding: 0.32rem 0.9rem; border-radius: 999px;
        background-color: {t["unsuit_bg"]}; color: {t["unsuit_fg"]}; font-weight: 600; font-size: 0.88rem;
        border: 1px solid {t["unsuit_bd"]};
    }}
    .skill-wrap {{ display: flex; flex-wrap: wrap; gap: 0.42rem; margin: 0.35rem 0 0.9rem 0; }}
    .skill-pill-match {{
        padding: 0.26rem 0.75rem; border-radius: 999px;
        background-color: {t["accent_soft"]}; color: {t["accent_text"]}; font-size: 0.83rem; font-weight: 500;
        border: 1px solid {t["accent_border"]};
    }}
    .skill-pill-missing {{
        padding: 0.26rem 0.75rem; border-radius: 999px;
        background-color: {t["miss_bg"]}; color: {t["miss_fg"]}; font-size: 0.83rem; font-weight: 500;
        border: 1px solid {t["miss_bd"]};
    }}
    .finding-card {{
        background: {t["surface"]};
        border: 1px solid {t["border"]};
        border-left: 4px solid {t["primary"]};
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
        box-shadow: {t["shadow"]};
    }}
    .finding-title {{ font-weight: 700; color: {t["text"]}; font-size: 0.92rem; }}
    .finding-desc {{ color: {t["text_muted"]}; font-size: 0.86rem; margin-top: 0.2rem; }}

    .app-footer {{
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid {t["border"]};
        color: {t["text_muted"]};
        font-size: 0.8rem;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        gap: 0.5rem;
    }}

    @media (max-width: 768px) {{
        .block-container {{ padding-left: 0.75rem; padding-right: 0.75rem; padding-top: 2.1rem; }}
        .hero-banner {{ padding: 0.95rem 1rem; }}
        .hero-left {{ gap: 0.75rem; min-width: 0; }}
        .hero-badges {{ gap: 0.38rem; }}
        .steps-bar {{ grid-template-columns: 1fr; }}
        [data-baseweb="tab-list"] {{ flex-wrap: wrap !important; }}
        [data-baseweb="tab"] {{ padding: 0.42rem 0.75rem !important; font-size: 0.85rem !important; }}
        .result-hero {{ padding: 1rem; gap: 1rem; }}
        .score-ring-wrap, .result-meta {{ min-width: 0; width: 100%; }}
        .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    @media (max-width: 480px) {{
        .meta-grid {{ grid-template-columns: 1fr; }}
        .kpi-grid {{ grid-template-columns: 1fr; }}
        .card-header-row {{ flex-wrap: wrap; gap: 0.35rem; }}
    }}
</style>
"""


PRESETS: Dict[str, Tuple[str, str]] = {
    "ML Engineer (Strong Match)": (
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
    "Python Backend Dev (Strong Match)": (
        "Aarav Sharma | Backend Python Engineer\n"
        "Experience: 4 years of experience building scalable APIs and microservices.\n"
        "Education: B.E. in Information Technology\n"
        "Technical Skills: Python, Django, FastAPI, PostgreSQL, REST APIs, Docker, Git, AWS, Linux\n"
        "Projects: Designed high-throughput REST APIs and automated CI/CD deployment.",
        "Job Title: Python Developer\n"
        "Role Overview: Build scalable backend services and clean REST endpoints.\n"
        "Mandatory Requirements: Python, SQL, REST APIs, Git\n"
        "Preferred Skills: Django, FastAPI, Docker, AWS\n"
        "Experience Required: 3+ years of relevant experience\n"
        "Qualification Required: Bachelor's degree in Computer Science or related field",
    ),
    "Data Scientist (Partial - Missing SQL)": (
        "Priya Kulkarni | Applied Data Scientist\n"
        "Experience: 2 years of experience in statistical modeling and NLP.\n"
        "Education: M.Sc. in Data Science\n"
        "Technical Skills: Python, Pandas, NumPy, Scikit-learn, Machine Learning, NLP, Statistics, Matplotlib",
        "Job Title: Data Scientist\n"
        "Mandatory Requirements: Python, Pandas, Scikit-learn, Machine Learning, SQL, Statistics\n"
        "Preferred Skills: XGBoost, Deep Learning\n"
        "Experience Required: 2+ years of relevant experience\n"
        "Qualification Required: Bachelor's or Master's degree in CS/Data Science",
    ),
    "Data Analyst (Missing Exp & Edu)": (
        "Rohan Verma | Data Analyst\n"
        "Technical Skills: SQL, Excel, Python, Pandas, Statistics, Power BI\n"
        "Projects: Built weekly KPI reporting dashboards and cleaned sales tables.",
        "Job Title: Data Analyst\n"
        "Mandatory Requirements: SQL, Excel, Data Visualization, Statistics\n"
        "Preferred Skills: Python, Tableau\n"
        "Experience Required: 2+ years\n"
        "Qualification Required: Bachelor's degree in CS, Math, or Economics",
    ),
    "AI Platform (Unseen Skills)": (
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
    "Senior Java (Low Exp Gap)": (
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
    "Adjacent Transfer (Data -> Web Dev)": (
        "Sneha Gupta | Data & Analytics Engineer\n"
        "Experience: 3 years of experience.\n"
        "Education: B.Tech in Computer Science\n"
        "Technical Skills: Python, SQL, Git, Docker, FastAPI, Tableau, Pandas",
        "Job Title: Full-Stack Web Developer\n"
        "Mandatory Requirements: HTML/CSS, JavaScript, React, Git\n"
        "Preferred Skills: TypeScript, Node.js, REST APIs, Docker\n"
        "Experience Required: 2+ years of relevant experience\n"
        "Qualification Required: Bachelor's degree in Computer Science",
    ),
    "Unrelated Profile (Sales -> DevOps)": (
        "Varun Mehta | Regional Sales Executive\n"
        "Experience: 5 years of experience in B2B sales and client account management.\n"
        "Education: Bachelor of Commerce (B.Com)\n"
        "Technical Skills: CRM, MS Word, Communication, Negotiation",
        "Job Title: DevOps / Cloud Engineer\n"
        "Mandatory Requirements: Linux, Docker, CI/CD, AWS\n"
        "Preferred Skills: Kubernetes, Python, Git\n"
        "Experience Required: 3+ years of relevant experience\n"
        "Qualification Required: Bachelor's degree in Computer Science or IT",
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


def _score_ring_svg(score: int, suitability: str, tokens: Dict[str, str]) -> str:
    color = "#10b981" if suitability == "Suitable" else ("#f59e0b" if suitability == "Partially Suitable" else "#ef4444")
    radius = 38
    circumference = 2 * 3.14159265 * radius
    offset = circumference * (1.0 - max(0, min(100, score)) / 100.0)
    return (
        f'<svg width="96" height="96" viewBox="0 0 96 96" aria-label="Matching Score {score}">'
        f'<circle cx="48" cy="48" r="{radius}" fill="none" stroke="{tokens["ring_track"]}" stroke-width="8" />'
        f'<circle cx="48" cy="48" r="{radius}" fill="none" stroke="{color}" stroke-width="8" '
        f'stroke-linecap="round" stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{offset:.2f}" '
        f'transform="rotate(-90 48 48)" />'
        f'<text x="48" y="47" text-anchor="middle" font-size="22" font-weight="700" fill="{tokens["text"]}">{score}</text>'
        f'<text x="48" y="63" text-anchor="middle" font-size="10" font-weight="600" fill="{tokens["text_muted"]}">OUT OF 100</text>'
        f'</svg>'
    )


def _styled_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    tokens: Dict[str, str],
    color: str = "#4f46e5",
    height: int = 220,
    horizontal: bool = False,
) -> alt.Chart:
    if horizontal:
        enc = dict(
            y=alt.Y(f"{x_col}:N", sort="-x", title=None),
            x=alt.X(f"{y_col}:Q", title=y_col),
        )
    else:
        enc = dict(
            x=alt.X(f"{x_col}:N", sort=None, title=None, axis=alt.Axis(labelAngle=-15)),
            y=alt.Y(f"{y_col}:Q", title=y_col),
        )
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color=color)
        .encode(**enc, tooltip=[x_col, y_col])
        .properties(height=height, background="transparent")
        .configure_axis(
            labelColor=tokens["text_muted"],
            titleColor=tokens["text_muted"],
            gridColor=tokens["chart_grid"],
            domainColor=tokens["border"],
        )
        .configure_view(strokeWidth=0)
    )


@st.cache_data(show_spinner=False)
def _load_json_if_exists(path_str: str) -> Dict[str, Any] | None:
    p = BASE_DIR / path_str
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _apply_jd_preset(preset_name: str) -> None:
    _, j_txt = PRESETS[preset_name]
    st.session_state["target_jd_input"] = j_txt
    st.session_state.pop("last_prediction", None)


def _render_single_screener_tab(tokens: Dict[str, str]) -> None:
    st.markdown(
        """
        <div class="steps-bar">
            <div class="step-item"><span class="step-num">1</span><span>Upload PDF or paste candidate resume</span></div>
            <div class="step-item"><span class="step-num">2</span><span>Enter or load a target job description</span></div>
            <div class="step-item"><span class="step-num">3</span><span>Click Analyse to view match &amp; gaps</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.caption("Sample Job Descriptions: Optionally load a sample JD, then upload or paste a candidate resume below.")
        q1, q2, q3 = st.columns([2.6, 1.1, 0.7])
        with q1:
            inline_preset = st.selectbox(
                "Sample Job Description",
                list(PRESETS.keys()),
                key="inline_preset_select",
                label_visibility="collapsed",
            )
        with q2:
            if st.button("Load Sample JD", width="stretch"):
                _apply_jd_preset(inline_preset)
        with q3:
            if st.button("Clear", width="stretch"):
                st.session_state["candidate_resume_input"] = ""
                st.session_state["target_jd_input"] = ""
                st.session_state.pop("last_uploaded_pdf_name", None)
                st.session_state.pop("last_prediction", None)

    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        with st.container(border=True):
            st.markdown(
                '<div class="card-header-row"><strong style="font-size:1.08rem;">Candidate Resume (Required)</strong>'
                '<span class="card-tag">PDF or Text</span></div>',
                unsafe_allow_html=True,
            )
            uploaded_pdf = st.file_uploader(
                "Upload PDF Resume",
                type=["pdf"],
                help="Selectable PDF text is extracted locally via PyPDF.",
            )
            if uploaded_pdf is not None:
                extracted_pdf_text, pdf_error = extract_text_from_pdf(uploaded_pdf.getvalue())
                if pdf_error:
                    st.warning(pdf_error)
                    st.session_state.pop("last_prediction", None)
                else:
                    st.success(f"Loaded `{uploaded_pdf.name}` ({len(extracted_pdf_text)} chars).")
                    st.session_state["candidate_resume_input"] = extracted_pdf_text
                    st.session_state["last_uploaded_pdf_name"] = uploaded_pdf.name
            elif st.session_state.get("last_uploaded_pdf_name"):
                st.session_state["candidate_resume_input"] = ""
                st.session_state.pop("last_uploaded_pdf_name", None)
                st.session_state.pop("last_prediction", None)

            resume_text = st.text_area(
                "Resume Content (Editable Plain Text)",
                key="candidate_resume_input",
                height=210,
                placeholder="Upload a PDF above OR paste the candidate's resume text here...",
            )

    with col_right:
        with st.container(border=True):
            st.markdown(
                '<div class="card-header-row"><strong style="font-size:1.08rem;">Target Job Description (Required)</strong>'
                '<span class="card-tag">Role Requirements</span></div>',
                unsafe_allow_html=True,
            )
            jd_text = st.text_area(
                "Job Description Content",
                key="target_jd_input",
                height=288,
                placeholder="Paste job title, mandatory requirements, preferred skills, experience, and degree...",
            )

    analyze_clicked = st.button("Analyse Candidate Suitability", type="primary", width="stretch")

    if analyze_clicked:
        if not clean_text(resume_text):
            st.session_state.pop("last_prediction", None)
            st.error("No resume provided. Please upload a readable PDF resume or paste resume text before analysing.")
            return
        if not clean_text(jd_text):
            st.session_state.pop("last_prediction", None)
            st.error("No job description provided. Please enter a target job description before analysing.")
            return

        with st.spinner("Running ML feature extraction and suitability model..."):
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
        cand_head = clean_text(resume_text).splitlines()[0][:45]
        jd_head = clean_text(jd_text).splitlines()[0][:45]
        history.insert(0, {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Candidate": cand_head,
            "Target Role": jd_head,
            "Score": result["matching_score"],
            "Suitability": result["suitability"],
            "Matched": len(result["matched_skills"]),
            "Missing Mandatory": len(result["missing_mandatory_requirements"]),
        })
        st.session_state["eval_history"] = history[:10]

    if "last_prediction" in st.session_state and clean_text(resume_text) and clean_text(jd_text):
        result = st.session_state["last_prediction"]
        signals = st.session_state["last_signals"]
        feat = signals["features"]
        res_prof = signals["resume_profile"]
        jd_reqs = signals["jd_requirements"]
        mand_total = max(1, len(jd_reqs["mandatory_skills"]))

        cand_exp_disp = f"{res_prof['experience_years']:g} yrs" if res_prof["experience_years"] is not None else "Not stated"
        req_exp_disp = f"{jd_reqs['required_experience_years']:g}+ yrs" if jd_reqs["required_experience_years"] is not None else "Not stated"
        cand_edu_disp = res_prof["education_label"] if res_prof["education_rank"] >= 0 else "Not stated"
        req_edu_disp = jd_reqs["required_education_label"] if jd_reqs["required_education_rank"] >= 0 else "Not stated"

        st.markdown(
            f"""
            <div class="result-hero">
                <div class="score-ring-wrap">
                    {_score_ring_svg(result['matching_score'], result['suitability'], tokens)}
                    <div>
                        <div class="kpi-label">Suitability Verdict</div>
                        <div style="margin-top:0.35rem;">{_suitability_badge_html(result['suitability'])}</div>
                        <div class="kpi-sub" style="margin-top:0.4rem;">Model-derived Matching Index</div>
                    </div>
                </div>
                <div class="result-meta">
                    <div class="meta-grid">
                        <div class="mini-stat">
                            <div class="mini-stat-label">Mandatory Skills</div>
                            <div class="mini-stat-val">{feat['mandatory_skill_coverage'] * 100:.0f}% ({len(signals['matched_mandatory_skills'])}/{mand_total})</div>
                        </div>
                        <div class="mini-stat">
                            <div class="mini-stat-label">Experience Match</div>
                            <div class="mini-stat-val">{cand_exp_disp} vs {req_exp_disp}</div>
                        </div>
                        <div class="mini-stat">
                            <div class="mini-stat-label">Qualification</div>
                            <div class="mini-stat-val">{cand_edu_disp} vs {req_edu_disp}</div>
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        left_res, right_res = st.columns([1.15, 1], gap="large")
        with left_res:
            with st.container(border=True):
                st.markdown("**Skill Alignment**")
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
                    "Percentage": [
                        float(result["matching_score"]),
                        round(feat["mandatory_skill_coverage"] * 100.0, 1),
                        round(feat["skill_coverage"] * 100.0, 1),
                        round(feat["optional_skill_coverage"] * 100.0, 1),
                    ],
                })
                st.altair_chart(
                    _styled_bar_chart(chart_df, "Dimension", "Percentage", tokens, color=tokens["primary"], height=215),
                    width="stretch",
                )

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


def _render_batch_screener_tab(tokens: Dict[str, str]) -> None:
    st.markdown(
        "Upload multiple candidate PDF resumes against a target job description to generate a ranked shortlist."
    )
    b1, b2 = st.columns([1.1, 1], gap="large")
    with b1:
        with st.container(border=True):
            st.subheader("Target Job Description")
            if st.button("Fill Sample ML Engineer JD", key="fill_batch_jd_btn"):
                st.session_state["batch_jd_area"] = PRESETS["ML Engineer (Strong Match)"][1]
            batch_jd = st.text_area(
                "Paste Job Description for Ranking",
                height=220,
                key="batch_jd_area",
                placeholder="Paste job title, mandatory requirements, preferred skills, experience, and degree...",
            )
    with b2:
        with st.container(border=True):
            st.subheader("Candidate Pool")
            batch_pdfs = st.file_uploader(
                "Upload Multiple PDF Resumes",
                type=["pdf"],
                accept_multiple_files=True,
                key="batch_pdf_uploader",
            )
            use_sample_pool = st.checkbox(
                f"Compare with {len(PRESETS)} built-in sample resumes (optional demo)",
                value=False,
            )

    if st.button("Screen & Rank Candidates", type="primary", width="stretch"):
        if not clean_text(batch_jd):
            st.error("Please enter a target job description first.")
            return
        if not batch_pdfs and not use_sample_pool:
            st.error("No resumes uploaded. Please upload at least one PDF resume (or enable the optional demo resumes).")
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
            st.warning("No readable resumes were found in the uploaded PDFs.")
            return

        rows = []
        details = {}
        with st.spinner(f"Scoring {len(pool)} candidate(s)..."):
            for cand_name, cand_txt in pool:
                pred = predict(cand_txt, batch_jd)
                details[cand_name] = pred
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
        st.altair_chart(
            _styled_bar_chart(ranked_df, "Candidate", "Matching Score", tokens, color=tokens["primary"], height=230, horizontal=True),
            width="stretch",
        )

        with st.expander("Inspect Individual Explanations", expanded=False):
            for _, row in ranked_df.iterrows():
                name = row["Candidate"]
                st.markdown(f"**#{row['Rank']} {name}** — `{row['Suitability']}` ({row['Matching Score']}/100)")
                st.caption(details[name]["prediction_explanation"])

        st.download_button(
            "Export Ranked Shortlist (CSV)",
            data=ranked_df.to_csv(index=False),
            file_name="ranked_candidates.csv",
            mime="text/csv",
        )


def _render_analytics_tab(tokens: Dict[str, str]) -> None:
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
                <div class="kpi-sub">Chosen by 5-fold CV Macro F1</div>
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
            st.markdown("**Model Comparison (Holdout Macro F1)**")
            comp_df = pd.DataFrame(eval_summary["comparison"])[
                ["name", "cv_macro_f1_mean", "test_macro_f1", "test_accuracy"]
            ].rename(columns={
                "name": "Model",
                "cv_macro_f1_mean": "5-Fold CV Macro F1",
                "test_macro_f1": "Holdout Macro F1",
                "test_accuracy": "Holdout Accuracy",
            })
            st.dataframe(comp_df, width="stretch", hide_index=True)
            st.altair_chart(
                _styled_bar_chart(comp_df, "Model", "Holdout Macro F1", tokens, color="#6366f1", height=230),
                width="stretch",
            )

    with c2:
        with st.container(border=True):
            st.markdown("**Holdout Macro F1 by Job Category**")
            cat_df = pd.DataFrame(eval_summary["category_metrics"]).sort_values("macro_f1", ascending=False)
            st.dataframe(cat_df, width="stretch", hide_index=True)
            st.altair_chart(
                _styled_bar_chart(cat_df, "job_category", "macro_f1", tokens, color="#10b981", height=230, horizontal=True),
                width="stretch",
            )

    st.subheader("Key EDA Insights")
    findings = [
        ("1. Mandatory Skill Coverage (r = 0.746)", "Mean coverage separates classes (Suitable 0.846 vs Partially Suitable 0.624 vs Unsuitable 0.214), yet IQR overlap makes multi-factor ML necessary."),
        ("2. Experience Deficit Downgrades", "Among >=75% mandatory-skill candidates, Suitable rate drops from 74.05% overall to 14.95% when experience lags by >1 year."),
        ("3. Missing Info != Confirmed Mismatch", "Omitting experience or degree triggers unverified flags rather than automatic Unsuitable rejection."),
        ("4. Resume Length Bias Avoided (r = 0.1237)", "L2-normalized TF-IDF and length ratios prevent verbose filler resumes from inflating match scores."),
        ("5. Adjacent Role Ambiguity", "Shared tools (Python, SQL, Git, Docker) cause 57.72% Partially Suitable / 38.93% Unsuitable in cross-role transfers."),
    ]
    for title, desc in findings:
        st.markdown(
            f'<div class="finding-card"><div class="finding-title">{title}</div>'
            f'<div class="finding-desc">{desc}</div></div>',
            unsafe_allow_html=True,
        )

    charts_dir = BASE_DIR / "assets" / "charts"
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
    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = False

    dark_mode = bool(st.session_state.get("dark_mode", False))
    tokens = _get_theme_tokens(dark_mode)
    st.markdown(_build_css(tokens), unsafe_allow_html=True)

    # Prominent Theme Bar directly above Hero Banner
    _, theme_col = st.columns([4.0, 1.4])
    with theme_col:
        st.toggle("Dark Mode", key="dark_mode")

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-left">
                <div class="hero-logo">TM</div>
                <div>
                    <h1 class="hero-title">CampusPe TalentMatch</h1>
                    <div class="hero-sub">
                        Intelligent Candidate–Job Suitability &amp; Requirement Alignment Platform
                    </div>
                </div>
            </div>
            <div class="hero-badges">
                <span class="hero-pill"><span class="status-dot"></span>Skills &amp; Experience Match</span>
                <span class="hero-pill">Missing-Info Aware</span>
                <span class="hero-pill">100% Local &amp; Private</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Sample Job Loader")
        selected_preset = st.selectbox("Choose Sample Job Role", list(PRESETS.keys()))
        if st.button("Load Sample Job Description", width="stretch"):
            _apply_jd_preset(selected_preset)
        st.caption("Loads only the Job Description. Upload a PDF or paste a resume to evaluate.")

        st.divider()
        st.subheader("Scoring Policy")
        st.write(
            "- **0–100 Matching Index** computed from trained model probabilities (`Suitable: 70–100`, `Partially Suitable: 40–69`, `Unsuitable: 0–39`).\n"
            "- **Missing vs. Mismatch:** Unstated experience or degree is flagged as *unverified missing information*, never penalized as a confirmed failure."
        )

    tab_eval, tab_batch, tab_analytics = st.tabs([
        "Candidate Evaluator",
        "Batch Shortlist Ranking",
        "Model & Dataset Insights",
    ])
    with tab_eval:
        _render_single_screener_tab(tokens)
    with tab_batch:
        _render_batch_screener_tab(tokens)
    with tab_analytics:
        _render_analytics_tab(tokens)

    st.markdown(
        """
        <div class="app-footer">
            <span>TalentMatch AI • Candidate Suitability &amp; Requirement Alignment</span>
            <span>Local Offline Inference</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
