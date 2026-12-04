"""TalentMatch AI — Responsive Recruitment Analytics & Candidate Suitability Web App."""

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
from src.ats_scoring import compute_ats_score
from src.feature_engineering import compute_structured_pair_signals
from src.preprocessing import SKILL_SYNONYMS, clean_text, extract_skills, validate_resume_document

BASE_DIR = Path(__file__).resolve().parent
FAVICON_PATH = BASE_DIR / "assets" / "favicon.png"

st.set_page_config(
    page_title="TalentMatch AI | Candidate Suitability Platform",
    page_icon=str(FAVICON_PATH) if FAVICON_PATH.exists() else "🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _get_theme_tokens(dark_mode: bool) -> Dict[str, str]:
    if dark_mode:
        return {
            "mode": "dark",
            "bg": "#0b1120",
            "surface": "#111a2e",
            "surface_alt": "#1a2640",
            "surface_elevated": "#162238",
            "border": "#2c3b59",
            "text": "#f1f5f9",
            "text_muted": "#94a3b8",
            "primary": "#3b82f6",
            "primary_hover": "#2563eb",
            "primary_grad": "linear-gradient(135deg, #2563eb 0%, #0284c7 100%)",
            "hero_grad": "linear-gradient(135deg, #0f172a 0%, #172554 55%, #1e3a8a 100%)",
            "hero_border": "#2563eb",
            "accent_soft": "rgba(59, 130, 246, 0.16)",
            "accent_border": "rgba(96, 165, 250, 0.38)",
            "accent_text": "#93c5fd",
            "ring_track": "#1e293b",
            "suit_bg": "rgba(16, 185, 129, 0.14)",
            "suit_fg": "#34d399",
            "suit_bd": "rgba(16, 185, 129, 0.4)",
            "part_bg": "rgba(245, 158, 11, 0.14)",
            "part_fg": "#fbbf24",
            "part_bd": "rgba(245, 158, 11, 0.4)",
            "unsuit_bg": "rgba(239, 68, 68, 0.14)",
            "unsuit_fg": "#f87171",
            "unsuit_bd": "rgba(239, 68, 68, 0.4)",
            "miss_bg": "rgba(244, 63, 94, 0.14)",
            "miss_fg": "#fda4af",
            "miss_bd": "rgba(244, 63, 94, 0.38)",
            "shadow": "0 8px 24px rgba(2, 6, 23, 0.55)",
            "chart_grid": "#1e293b",
        }
    return {
        "mode": "light",
        "bg": "#f4f7fb",
        "surface": "#ffffff",
        "surface_alt": "#f8fafc",
        "surface_elevated": "#ffffff",
        "border": "#dce4f0",
        "text": "#0f172a",
        "text_muted": "#475569",
        "primary": "#2563eb",
        "primary_hover": "#1d4ed8",
        "primary_grad": "linear-gradient(135deg, #1d4ed8 0%, #0284c7 100%)",
        "hero_grad": "linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #1d4ed8 100%)",
        "hero_border": "#1e40af",
        "accent_soft": "#eff6ff",
        "accent_border": "#bfdbfe",
        "accent_text": "#1d4ed8",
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
    /* Prevent horizontal scrolling & mobile overflow globally */
    *, *::before, *::after {{
        box-sizing: border-box;
    }}
    html, body, .stApp, [data-testid="stAppViewContainer"], .main {{
        background-color: {t["bg"]};
        color: {t["text"]};
        max-width: 100% !important;
        overflow-x: hidden !important;
    }}
    [data-testid="stHeader"] {{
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
    [data-testid="stAlertContainer"],
    [role="alert"],
    [data-baseweb="notification"] {{
        background-color: {t["surface_alt"]} !important;
        color: {t["text"]} !important;
        border: 1px solid {t["border"]} !important;
        border-radius: 10px !important;
        overflow: hidden !important;
    }}
    [data-testid="stAlert"] > div,
    [data-testid="stAlertContainer"] > div,
    [data-testid="stAlertContentError"],
    [data-testid="stAlertContentInfo"],
    [data-testid="stAlertContentWarning"],
    [data-testid="stAlertContentSuccess"] {{
        background-color: transparent !important;
        border: none !important;
        border-radius: 0 !important;
    }}
    [data-testid="stAlert"] *,
    [data-testid="stAlertContainer"] *,
    [role="alert"] *,
    [data-baseweb="notification"] * {{
        color: {t["text"]} !important;
    }}
    [data-testid="stAlert"]:has([data-testid="stAlertContentError"]),
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{
        border-left: 4px solid #ef4444 !important;
    }}
    [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]),
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {{
        border-left: 4px solid #f59e0b !important;
    }}
    [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]),
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{
        border-left: 4px solid #10b981 !important;
    }}
    [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]),
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {{
        border-left: 4px solid {t["primary"]} !important;
    }}
    .block-container {{
        padding-top: 3.35rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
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

    /* Elevated cards & form inputs (single outer BaseWeb borders — never double-boxed) */
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: {t["surface"]};
        border: 1px solid {t["border"]} !important;
        border-radius: 14px !important;
        box-shadow: {t["shadow"]};
    }}
    [data-testid="stTextArea"] [data-testid="stTextAreaRootElement"] div,
    [data-testid="stTextArea"] textarea,
    [data-testid="stTextInput"] [data-testid="stTextInputRootElement"] div,
    [data-testid="stTextInput"] input {{
        background-color: {t["surface_alt"]} !important;
        color: {t["text"]} !important;
        -webkit-text-fill-color: {t["text"]} !important;
        border: none !important;
        border-color: transparent !important;
        outline: none !important;
        box-shadow: none !important;
        caret-color: {t["text"]} !important;
    }}
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] * {{
        background-color: transparent !important;
        color: {t["text"]} !important;
    }}
    [data-testid="stTextArea"] [data-testid="stTextAreaRootElement"],
    [data-testid="stTextInput"] [data-testid="stTextInputRootElement"],
    [data-testid="stTextArea"] [data-baseweb="textarea"],
    [data-testid="stTextInput"] [data-baseweb="input"] {{
        background-color: {t["surface_alt"]} !important;
        border: 1px solid {t["border"]} !important;
        border-radius: 10px !important;
        overflow: hidden !important;
    }}
    [data-testid="stTextArea"] [data-testid="stTextAreaRootElement"] > div,
    [data-testid="stTextInput"] [data-testid="stTextInputRootElement"] > div {{
        border: none !important;
        box-shadow: none !important;
    }}
    [data-testid="stTextArea"] textarea {{
        resize: none !important;
    }}
    [data-testid="stTextArea"] [data-testid="stTextAreaRootElement"]:focus-within,
    [data-testid="stTextInput"] [data-testid="stTextInputRootElement"]:focus-within,
    [data-baseweb="select"] > div:focus-within {{
        border-color: {t["primary"]} !important;
        box-shadow: 0 0 0 2px {t["accent_soft"]} !important;
    }}
    textarea::placeholder, input::placeholder {{
        color: {t["text_muted"]} !important;
        -webkit-text-fill-color: {t["text_muted"]} !important;
        opacity: 0.85 !important;
    }}
    [data-baseweb="select"] > div div,
    [data-baseweb="select"] > div span,
    [data-baseweb="select"] > div input {{
        background-color: transparent !important;
        color: {t["text"]} !important;
        border: none !important;
        box-shadow: none !important;
    }}
    [data-baseweb="select"] > div {{
        background-color: {t["surface_alt"]} !important;
        color: {t["text"]} !important;
        border: 1px solid {t["border"]} !important;
        border-radius: 10px !important;
    }}
    [data-baseweb="select"] svg {{
        fill: {t["text"]} !important;
        color: {t["text"]} !important;
    }}
    [role="listbox"], [data-baseweb="popover"], [data-baseweb="popover"] > div {{
        background-color: {t["surface"]} !important;
        color: {t["text"]} !important;
        border: 1px solid {t["border"]} !important;
        border-radius: 10px !important;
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
    /* Uploaded PDF chips — readable text & theme surface in both Light & Dark modes */
    [data-testid="stFileUploader"] ul,
    [data-testid="stFileUploaderFile"],
    [data-testid="stUploadedFile"] {{
        background-color: {t["surface_alt"]} !important;
        color: {t["text"]} !important;
        border: 1px solid {t["border"]} !important;
        border-radius: 10px !important;
    }}
    [data-testid="stFileUploaderFileName"],
    [data-testid="stFileUploaderFileData"],
    [data-testid="stFileUploaderFile"] span,
    [data-testid="stFileUploaderFile"] small,
    [data-testid="stUploadedFile"] * {{
        color: {t["text"]} !important;
        background-color: transparent !important;
    }}
    [data-testid="stFileUploaderFile"] svg,
    [data-testid="stFileUploaderDeleteBtn"] svg,
    [data-testid="stUploadedFile"] svg {{
        fill: {t["text_muted"]} !important;
        color: {t["text_muted"]} !important;
    }}
    [data-testid="stDataFrame"] {{
        background-color: {t["surface"]} !important;
        border: 1px solid {t["border"]} !important;
        border-radius: 10px !important;
        overflow: hidden !important;
    }}
    {"[data-testid='stDataFrame'] > div { filter: invert(0.90) sepia(0.22) hue-rotate(185deg) saturate(1.45); }" if t["mode"] == "dark" else ""}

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
        gap: 0.5rem;
        margin-bottom: 0.45rem;
    }}
    .card-tag {{
        background: {t["accent_soft"]};
        color: {t["accent_text"]};
        border: 1px solid {t["accent_border"]};
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        white-space: nowrap;
        flex-shrink: 0;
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
    .finding-desc {{ color: {t["text_muted"]}; font-size: 0.86rem; margin-top: 0.2rem; overflow-wrap: anywhere; }}
    .hero-brand-link {{
        display: flex;
        align-items: center;
        gap: 1rem;
        text-decoration: none !important;
        color: inherit !important;
        min-width: 0;
    }}
    .hero-brand-link:hover .hero-logo {{
        background: rgba(255, 255, 255, 0.24);
        transform: translateY(-1px);
    }}

    .app-footer {{
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid {t["border"]};
        color: {t["text_muted"]};
        font-size: 0.82rem;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.65rem;
    }}
    .app-footer a {{
        color: {t["accent_text"]} !important;
        text-decoration: none !important;
        font-weight: 600;
    }}
    .app-footer a:hover {{
        text-decoration: underline !important;
    }}
    .sidebar-stat-box {{
        background: {t["surface_alt"]};
        border: 1px solid {t["border"]};
        border-radius: 10px;
        padding: 0.65rem 0.8rem;
        margin: 0.35rem 0 0.65rem 0;
        font-size: 0.83rem;
        color: {t["text"]};
    }}

    @media (max-width: 768px) {{
        .block-container {{ padding-left: 0.75rem !important; padding-right: 0.75rem !important; padding-top: 2.3rem !important; max-width: 100% !important; overflow-x: hidden !important; }}
        .hero-banner {{ padding: 0.95rem 1rem; }}
        .hero-left, .hero-brand-link {{ gap: 0.75rem; min-width: 0; max-width: 100%; }}
        .hero-badges {{ gap: 0.38rem; max-width: 100%; }}
        .hero-pill {{ white-space: normal; word-break: break-word; }}
        .steps-bar {{ grid-template-columns: 1fr; }}
        [data-baseweb="tab-list"] {{ flex-wrap: wrap !important; max-width: 100% !important; }}
        [data-baseweb="tab"] {{ padding: 0.42rem 0.75rem !important; font-size: 0.85rem !important; }}
        .result-hero {{ padding: 1rem; gap: 1rem; }}
        .score-ring-wrap, .result-meta {{ min-width: 0; width: 100%; }}
        .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
        [data-testid="collapsedControl"] button,
        [data-testid="stExpandSidebarButton"] button {{ min-width: 40px !important; min-height: 40px !important; }}
    }}
    @media (max-width: 480px) {{
        .meta-grid {{ grid-template-columns: 1fr; }}
        .kpi-grid {{ grid-template-columns: 1fr; }}
        .card-header-row {{ flex-wrap: wrap; gap: 0.35rem; }}
        .app-footer {{ flex-direction: column; align-items: flex-start; }}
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

DEPARTMENT_JD_BANK: Dict[str, Dict[str, str]] = {
    "AIML": {
        "ML Engineer (Strong Match)": PRESETS["ML Engineer (Strong Match)"][1],
        "AI Platform (Unseen Skills)": PRESETS["AI Platform (Unseen Skills)"][1],
        "Data Scientist (NLP & ML)": PRESETS["Data Scientist (Partial - Missing SQL)"][1],
        "Data Analyst (BI & SQL)": PRESETS["Data Analyst (Missing Exp & Edu)"][1],
        "Trainee AI / LLM Engineer": (
            "Job Title: Trainee Engineer (AI / Software)\n"
            "Role Overview: Build, test, and evaluate Python, web, and LLM/RAG AI workflows.\n"
            "Mandatory Requirements: Python, Data Structures & Algorithms, Git, SQL, HTML/CSS, JavaScript, REST APIs\n"
            "Preferred Skills: React, LLMs, Prompt Engineering, RAG, Embeddings\n"
            "Experience Required: 0-1 years (Fresher / 2026-2027 Pass Out)\n"
            "Qualification Required: B.E./B.Tech in CSE, ISE, ECE, or AIML"
        ),
    },
    "CSE": {
        "Python Backend Developer": PRESETS["Python Backend Dev (Strong Match)"][1],
        "Senior Java Developer": PRESETS["Senior Java (Low Exp Gap)"][1],
        "Full-Stack Web Developer": PRESETS["Adjacent Transfer (Data -> Web Dev)"][1],
    },
    "ISE": {
        "DevOps / Cloud Engineer": PRESETS["Unrelated Profile (Sales -> DevOps)"][1],
        "QA Automation / SDET Engineer": (
            "Job Title: Software Development Engineer in Test (SDET)\n"
            "Role Overview: Build automated API, UI, and regression test suites in CI pipelines.\n"
            "Mandatory Requirements: Python, Pytest, REST APIs, SQL, Git\n"
            "Preferred Skills: Selenium, CI/CD, Docker, Linux\n"
            "Experience Required: 1+ years of experience\n"
            "Qualification Required: B.E./B.Tech in CSE, ISE, or IT"
        ),
    },
    "ECE": {
        "Embedded Systems & IoT Engineer": (
            "Job Title: Embedded Systems & IoT Engineer\n"
            "Role Overview: Design, program, and debug microcontroller-based hardware/IoT firmware and sensor telemetry.\n"
            "Mandatory Requirements: C, Embedded C, ESP32, STM32, RTOS, UART/SPI/I2C\n"
            "Preferred Skills: Python, MQTT, PCB Design, Git, Linux\n"
            "Experience Required: 0-2 years of relevant experience\n"
            "Qualification Required: B.E./B.Tech in ECE, EEE, or CSE"
        ),
        "VLSI Design & Verification Trainee": (
            "Job Title: VLSI RTL Design & Verification Trainee\n"
            "Role Overview: Write RTL modules, testbenches, and run functional/timing verification.\n"
            "Mandatory Requirements: Verilog, SystemVerilog, Digital Electronics, RTL Design, FPGA\n"
            "Preferred Skills: UVM, Python, Linux, Static Timing Analysis\n"
            "Experience Required: 0-1 years of relevant experience\n"
            "Qualification Required: B.E./B.Tech in ECE or EEE"
        ),
    },
    "MECH": {
        "Mechanical CAD & Design Engineer": (
            "Job Title: Mechanical Design & CAD Engineer\n"
            "Role Overview: Create 3D assemblies, manufacturing drawings, tolerances, and structural simulations.\n"
            "Mandatory Requirements: AutoCAD, SolidWorks, GD&T, Engineering Drawing, CATIA\n"
            "Preferred Skills: ANSYS, FEA, Sheet Metal, Manufacturing Processes\n"
            "Experience Required: 1+ years of experience\n"
            "Qualification Required: B.E./B.Tech in Mechanical Engineering"
        ),
        "Graduate Engineer Trainee (Manufacturing & Quality)": (
            "Job Title: Graduate Engineer Trainee - Production & Quality\n"
            "Role Overview: Oversee shop-floor quality inspection, process optimization, and root-cause analysis.\n"
            "Mandatory Requirements: Quality Control, Lean Manufacturing, Six Sigma, AutoCAD, Excel\n"
            "Preferred Skills: CAD, Minitab, Kaizen, Supply Chain\n"
            "Experience Required: 0-1 years (Fresher GET)\n"
            "Qualification Required: B.E./B.Tech in Mechanical or Industrial Engineering"
        ),
    },
    "CIVIL": {
        "Site & Structural Engineer (GET)": (
            "Job Title: Graduate Engineer Trainee - Civil & Structural\n"
            "Role Overview: Support structural drafting, quantity estimation, billing, and site quality execution.\n"
            "Mandatory Requirements: AutoCAD, STAAD.Pro, Quantity Surveying, BOQ, Concrete Technology\n"
            "Preferred Skills: Revit, MS Project, Site Supervision, Excel\n"
            "Experience Required: 0-2 years of site or internship experience\n"
            "Qualification Required: B.E./B.Tech in Civil Engineering"
        ),
        "BIM & Infrastructure Planning Engineer": (
            "Job Title: BIM & Planning Engineer\n"
            "Role Overview: Coordinate 3D BIM models, project schedules, and cost estimation.\n"
            "Mandatory Requirements: Revit, AutoCAD, MS Project, Estimation & Costing\n"
            "Preferred Skills: Primavera P6, Navisworks, Civil 3D, Excel\n"
            "Experience Required: 1+ years of relevant experience\n"
            "Qualification Required: B.E./B.Tech in Civil Engineering"
        ),
    },
    "EEE": {
        "Electrical & PLC Automation Engineer": (
            "Job Title: Electrical & Industrial Automation Engineer\n"
            "Role Overview: Program industrial PLC/SCADA panels, motor drives, and power distribution schematics.\n"
            "Mandatory Requirements: PLC, SCADA, AutoCAD Electrical, Control Systems, Power Systems\n"
            "Preferred Skills: MATLAB, Simulink, Embedded C, Testing & Commissioning\n"
            "Experience Required: 0-2 years of relevant experience\n"
            "Qualification Required: B.E./B.Tech in EEE or ECE"
        ),
    },
}


def _get_department_jd_bank() -> Dict[str, Dict[str, str]]:
    """Return built-in department JDs merged with private session-added custom JDs/circulars."""
    bank: Dict[str, Dict[str, str]] = {dept: dict(roles) for dept, roles in DEPARTMENT_JD_BANK.items()}
    custom_store: Dict[str, Dict[str, str]] = st.session_state.get("custom_jds", {})
    for dept, roles in custom_store.items():
        if not roles:
            continue
        target = bank.setdefault(dept, {})
        for role_name, jd_body in roles.items():
            target[role_name] = jd_body
    return bank


def _get_roles_for_department(bank: Dict[str, Dict[str, str]], dept: str) -> Dict[str, str]:
    if dept == "All Departments":
        merged: Dict[str, str] = {}
        for d_name, roles in bank.items():
            for r_name, r_text in roles.items():
                label = r_name if r_name not in merged else f"{r_name} ({d_name})"
                merged[label] = r_text
        return merged
    return dict(bank.get(dept, {}))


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
    if label in {"Suitable", "ATS Ready"}:
        cls = "badge-suitable"
    elif label in {"Partially Suitable", "Needs Minor Fixes"}:
        cls = "badge-partial"
    else:
        cls = "badge-unsuitable"
    return f'<span class="{cls}">{label}</span>'


def _score_ring_svg(score: int, suitability: str, tokens: Dict[str, str]) -> str:
    color = (
        "#10b981"
        if suitability in {"Suitable", "ATS Ready"}
        else ("#f59e0b" if suitability in {"Partially Suitable", "Needs Minor Fixes"} else "#ef4444")
    )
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

    bank = _get_department_jd_bank()
    dept_options = ["All Departments"] + list(bank.keys())

    with st.container(border=True):
        st.caption(
            "Department Job & Circular Loader: Pick a department & role or add your own JD/circular below. Loads only the Job Description — upload a PDF or paste a resume to evaluate."
        )
        q0, q1, q2, q3 = st.columns([1.2, 2.0, 1.1, 0.7])
        with q0:
            selected_dept = st.selectbox(
                "Department",
                dept_options,
                key="inline_dept_select",
                label_visibility="collapsed",
            )
        dept_roles = _get_roles_for_department(bank, selected_dept)
        role_names = list(dept_roles.keys()) or ["No roles saved yet"]
        with q1:
            inline_preset = st.selectbox(
                "Sample Job Description",
                role_names,
                key="inline_preset_select",
                label_visibility="collapsed",
            )
        jd_notice: Tuple[str, str] | None = None
        with q2:
            if st.button("Load Sample JD", width="stretch"):
                if inline_preset in dept_roles:
                    st.session_state["target_jd_input"] = dept_roles[inline_preset]
                    st.session_state.pop("last_prediction", None)
                    jd_notice = ("success", f"Loaded **{inline_preset}** Job Description.")
                else:
                    jd_notice = ("warning", "No Job Description available in this department yet. Add one below.")
        with q3:
            if st.button("Clear", width="stretch"):
                st.session_state["candidate_resume_input"] = ""
                st.session_state["target_jd_input"] = ""
                st.session_state.pop("last_uploaded_pdf_name", None)
                st.session_state.pop("last_prediction", None)
                st.toast("Cleared resume and job description inputs.")
        if jd_notice is not None:
            level, msg = jd_notice
            if level == "success":
                st.success(msg)
            else:
                st.warning(msg)

    with st.expander("Add Your Own Job Role / Department JD / Campus Circular (PDF or Text)", expanded=False):
        st.caption("Save custom job descriptions or campus placement circulars privately in your browser session to reuse across all tabs.")
        c_d, c_r = st.columns([1, 1.8])
        with c_d:
            custom_dept_choices = ["CSE", "AIML", "ISE", "ECE", "MECH", "CIVIL", "EEE", "Custom / Circulars"]
            custom_dept = st.selectbox("Department", custom_dept_choices, key="custom_jd_dept")
        with c_r:
            custom_role = st.text_input(
                "Job Role / Circular Title",
                key="custom_jd_role",
                placeholder="e.g., Kaizentrix - Trainee Engineer (Circular)",
            )
        circ_pdf = st.file_uploader(
            "Optional: Upload Job Description or Campus Circular PDF",
            type=["pdf"],
            key="custom_jd_pdf_uploader",
            help="Text extracted locally via PyPDF will populate the JD editor below.",
        )
        if circ_pdf is not None and st.session_state.get("last_custom_jd_pdf") != circ_pdf.name:
            circ_txt, circ_err = extract_text_from_pdf(circ_pdf.getvalue())
            if circ_err:
                st.warning(circ_err)
            else:
                st.session_state["custom_jd_body"] = circ_txt
                st.session_state["last_custom_jd_pdf"] = circ_pdf.name
                st.success(f"Extracted circular/JD text from `{circ_pdf.name}` ({len(circ_txt)} chars).")

        custom_body = st.text_area(
            "Job Description / Circular Requirements",
            key="custom_jd_body",
            height=140,
            placeholder="Paste circular text or JD: Job Title, Mandatory Requirements, Preferred Skills, Experience, Qualification...",
        )
        cb1, cb2 = st.columns([1.4, 1])
        with cb1:
            if st.button("Save & Load Custom JD", key="save_custom_jd_btn", width="stretch"):
                clean_title = clean_text(custom_role)
                clean_body = clean_text(custom_body)
                if not clean_title or not clean_body:
                    st.error("Please enter both a Job Role / Circular Title and JD text before saving.")
                else:
                    store: Dict[str, Dict[str, str]] = st.session_state.setdefault("custom_jds", {})
                    store.setdefault(custom_dept, {})[clean_title] = clean_body
                    st.session_state["target_jd_input"] = clean_body
                    st.session_state.pop("last_prediction", None)
                    st.session_state["custom_jd_notice"] = (
                        f"Saved `{clean_title}` under `{custom_dept}` and loaded it into Target Job Description!"
                    )
                    st.rerun()
        if st.session_state.get("custom_jd_notice"):
            st.success(st.session_state.pop("custom_jd_notice"))
        with cb2:
            saved_custom = st.session_state.get("custom_jds", {})
            flat_custom = [(d, r) for d, roles in saved_custom.items() for r in roles]
            if flat_custom:
                del_label = st.selectbox(
                    "Remove Saved Custom JD",
                    [f"{d}: {r}" for d, r in flat_custom],
                    key="delete_custom_jd_select",
                    label_visibility="collapsed",
                )
                if st.button("Delete Selected", key="delete_custom_jd_btn", width="stretch"):
                    d_sel, r_sel = del_label.split(": ", 1)
                    saved_custom.get(d_sel, {}).pop(r_sel, None)
                    if not saved_custom.get(d_sel):
                        saved_custom.pop(d_sel, None)
                    st.toast(f"Removed custom JD `{r_sel}`.")
                    st.rerun()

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
                    is_resume, doc_reason = validate_resume_document(extracted_pdf_text)
                    st.session_state["candidate_resume_input"] = extracted_pdf_text
                    st.session_state["last_uploaded_pdf_name"] = uploaded_pdf.name
                    if not is_resume:
                        st.warning(
                            f"Uploaded file `{uploaded_pdf.name}` does not look like a candidate resume: {doc_reason}"
                        )
                        st.session_state.pop("last_prediction", None)
                    else:
                        st.success(f"Loaded resume `{uploaded_pdf.name}` ({len(extracted_pdf_text)} chars).")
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
        is_resume, doc_reason = validate_resume_document(resume_text)
        if not is_resume:
            st.session_state.pop("last_prediction", None)
            st.error(
                f"Uploaded content does not appear to be a valid candidate resume: {doc_reason} "
                "Please upload an actual candidate resume PDF or paste resume text."
            )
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
        "Upload multiple candidate PDF resumes (or paste candidate resumes separated by `---`) against a target job description to generate a ranked shortlist."
    )
    b1, b2 = st.columns([1.05, 1], gap="large")
    with b1:
        with st.container(border=True):
            st.subheader("Target Job Description")
            b_bank = _get_department_jd_bank()
            b_depts = ["All Departments"] + list(b_bank.keys())
            bd1, bd2 = st.columns([1, 1.6])
            with bd1:
                b_dept = st.selectbox("Department", b_depts, key="batch_dept_select")
            b_roles = _get_roles_for_department(b_bank, b_dept)
            with bd2:
                b_role = st.selectbox("Role / Circular", list(b_roles.keys()) or ["None"], key="batch_role_select")

            bb1, bb2 = st.columns([1, 1.2])
            batch_jd_notice: str | None = None
            with bb1:
                if st.button("Load Selected JD", key="batch_load_dept_jd_btn", width="stretch"):
                    if b_role in b_roles:
                        st.session_state["batch_jd_area"] = b_roles[b_role]
                        batch_jd_notice = f"Loaded **{b_role}** Job Description."
            with bb2:
                if st.button("Fill Sample ML Engineer JD", key="fill_batch_jd_btn", width="stretch"):
                    st.session_state["batch_jd_area"] = PRESETS["ML Engineer (Strong Match)"][1]
                    batch_jd_notice = "Loaded sample **ML Engineer** Job Description."
            if batch_jd_notice:
                st.success(batch_jd_notice)
            batch_jd = st.text_area(
                "Paste Job Description for Ranking",
                height=215,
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
            batch_pasted = st.text_area(
                "Or Paste Multiple Resumes (separate each resume with `---`)",
                height=145,
                key="batch_pasted_resumes",
                placeholder="Candidate 1 resume text...\n---\nCandidate 2 resume text...",
            )

    if st.button("Screen & Rank Candidates", type="primary", width="stretch"):
        if not clean_text(batch_jd):
            st.error("Please enter a target job description first.")
            return
        if not batch_pdfs and not clean_text(batch_pasted):
            st.error(
                "No resumes provided. Please upload one or more PDF resumes or paste candidate resumes separated by `---` before ranking."
            )
            return

        pool: List[Tuple[str, str]] = []
        skipped_docs: List[str] = []
        if batch_pdfs:
            for f in batch_pdfs:
                txt, err = extract_text_from_pdf(f.getvalue())
                if err:
                    st.warning(f"Skipped `{f.name}`: {err}")
                    skipped_docs.append(f.name)
                else:
                    is_resume, doc_reason = validate_resume_document(txt)
                    if not is_resume:
                        st.warning(f"Skipped `{f.name}` (not recognized as a resume): {doc_reason}")
                        skipped_docs.append(f.name)
                    else:
                        pool.append((f.name, txt))

        if clean_text(batch_pasted):
            chunks = [c.strip() for c in batch_pasted.split("---") if clean_text(c)]
            for idx, chunk in enumerate(chunks, start=1):
                first_line = clean_text(chunk).splitlines()[0][:36]
                label = f"Pasted #{idx}: {first_line}"
                is_resume, doc_reason = validate_resume_document(chunk)
                if not is_resume:
                    st.warning(f"Skipped `{label}` (not recognized as a resume): {doc_reason}")
                    skipped_docs.append(label)
                else:
                    pool.append((label, chunk))

        if not pool:
            if skipped_docs:
                st.error(
                    "None of the uploaded files or pasted entries were recognized as valid candidate resumes. "
                    "Please upload actual resume PDFs or paste valid resume text."
                )
            else:
                st.warning("No readable resumes were found in your uploaded PDFs or pasted text.")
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

        batch_hist: List[Dict[str, Any]] = st.session_state.setdefault("batch_history", [])
        jd_head = clean_text(batch_jd).splitlines()[0][:45]
        for _, row in ranked_df.iterrows():
            batch_hist.insert(0, {
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Candidate": row["Candidate"],
                "Target Role": jd_head,
                "Score": row["Matching Score"],
                "Suitability": row["Suitability"],
                "Source": "Batch",
            })
        st.session_state["batch_history"] = batch_hist[:20]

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


SKILL_DOMAINS: Dict[str, str] = {
    "Python": "Programming", "Java": "Programming", "JavaScript": "Programming",
    "TypeScript": "Programming", "C++": "Programming", "C#": "Programming",
    "Go": "Programming", "Rust": "Programming", "R": "Programming",
    "Scikit-learn": "ML & AI", "Machine Learning": "ML & AI", "Deep Learning": "ML & AI",
    "Natural Language Processing": "ML & AI", "TensorFlow": "ML & AI",
    "PyTorch": "ML & AI", "XGBoost": "ML & AI", "MLOps": "ML & AI",
    "SQL": "Data & Analytics", "Pandas": "Data & Analytics", "NumPy": "Data & Analytics",
    "Statistics": "Data & Analytics", "Data Visualization": "Data & Analytics",
    "Power BI": "Data & Analytics", "Tableau": "Data & Analytics",
    "Excel": "Data & Analytics", "Spark": "Data & Analytics",
    "Django": "Web & APIs", "Flask": "Web & APIs", "FastAPI": "Web & APIs",
    "Spring Boot": "Web & APIs", "Hibernate": "Web & APIs", "React": "Web & APIs",
    "Node.js": "Web & APIs", "HTML/CSS": "Web & APIs", "REST APIs": "Web & APIs",
    "Microservices": "Web & APIs",
    "Git": "Cloud & DevOps", "Docker": "Cloud & DevOps", "Kubernetes": "Cloud & DevOps",
    "AWS": "Cloud & DevOps", "CI/CD": "Cloud & DevOps", "Linux": "Cloud & DevOps",
    "Data Structures & Algorithms": "CS Fundamentals", "System Design": "CS Fundamentals",
}


def _render_insights_tab(tokens: Dict[str, str]) -> None:
    st.markdown(
        "Review your private browser-session screening activity, test live skill alias normalization, and see how suitability scores are calculated."
    )

    single_hist = [
        {
            "Time": item["Time"],
            "Candidate": item["Candidate"],
            "Target Role": item["Target Role"],
            "Score": item["Score"],
            "Suitability": item["Suitability"],
            "Source": "Single",
        }
        for item in st.session_state.get("eval_history", [])
    ]
    batch_hist = st.session_state.get("batch_history", [])
    ats_hist = [
        {
            "Time": item["Time"],
            "Candidate": item["Candidate"],
            "Target Role": item["Target Role"],
            "Score": item["Score"],
            "Suitability": item["Verdict"],
            "Source": "ATS",
        }
        for item in st.session_state.get("ats_history", [])
    ]
    combined = single_hist + batch_hist + ats_hist

    st.subheader("Your Private Session Overview")
    st.caption("Private to your current browser tab only — never visible to other visitors and cleared when you close or reset.")
    if not combined:
        st.info(
            "No candidates have been screened in your session yet. Evaluate a resume in **Candidate Evaluator**, run **Batch Shortlist Ranking**, or audit formatting in **ATS Score Checker** to track live session metrics here."
        )
    else:
        hist_df = pd.DataFrame(combined)
        suitable_cnt = int(hist_df["Suitability"].isin(["Suitable", "ATS Ready"]).sum())
        partial_cnt = int(hist_df["Suitability"].isin(["Partially Suitable", "Needs Minor Fixes"]).sum())
        avg_score = float(hist_df["Score"].mean())
        st.markdown(
            f"""
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Total Screened</div>
                    <div class="kpi-value">{len(hist_df)}</div>
                    <div class="kpi-sub">Private to this browser</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Suitable Candidates</div>
                    <div class="kpi-value">{suitable_cnt}</div>
                    <div class="kpi-sub">Score band 70–100</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Partially Suitable</div>
                    <div class="kpi-value">{partial_cnt}</div>
                    <div class="kpi-sub">Score band 40–69</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Average Match Index</div>
                    <div class="kpi-value">{avg_score:.1f} / 100</div>
                    <div class="kpi-sub">Across single &amp; batch runs</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns([1.3, 1], gap="large")
        with c1:
            st.dataframe(hist_df, width="stretch", hide_index=True)
        with c2:
            counts_df = (
                hist_df["Suitability"]
                .value_counts()
                .rename_axis("Suitability")
                .reset_index(name="Candidates")
            )
            st.altair_chart(
                _styled_bar_chart(counts_df, "Suitability", "Candidates", tokens, color=tokens["primary"], height=220),
                width="stretch",
            )
        act1, act2 = st.columns([1.4, 1])
        with act1:
            st.download_button(
                "Export Session Report (CSV)",
                data=hist_df.to_csv(index=False),
                file_name="session_screening_history.csv",
                mime="text/csv",
                width="stretch",
            )
        with act2:
            if st.button("Clear Session History", key="tab_clear_history_btn", width="stretch"):
                st.session_state.pop("eval_history", None)
                st.session_state.pop("batch_history", None)
                st.session_state.pop("ats_history", None)
                st.toast("Cleared session screening history.")
                st.rerun()

    st.divider()
    st.subheader("Supported Skill & Alias Normalizer")
    st.caption(
        "TalentMatch normalizes shorthand variations across 44 canonical skills and also matches unlisted skills directly from the job description."
    )
    f1, f2 = st.columns([1.8, 1])
    with f1:
        search_q = st.text_input(
            "Filter recognized skills or shorthand aliases",
            key="skill_alias_search",
            placeholder="e.g., sklearn, kubernetes, pytorch, ml, js...",
        )
    with f2:
        domains = ["All Domains"] + sorted(set(SKILL_DOMAINS.values()))
        selected_domain = st.selectbox("Filter by Domain", domains, key="skill_domain_filter")

    alias_rows = [
        {
            "Canonical Skill": canonical,
            "Domain": SKILL_DOMAINS.get(canonical, "General"),
            "Recognized Aliases": ", ".join(aliases),
        }
        for canonical, aliases in sorted(SKILL_SYNONYMS.items(), key=lambda kv: kv[0].lower())
    ]
    alias_df = pd.DataFrame(alias_rows)
    if selected_domain != "All Domains":
        alias_df = alias_df[alias_df["Domain"] == selected_domain]
    if clean_text(search_q):
        q = search_q.strip().lower()
        alias_df = alias_df[
            alias_df["Canonical Skill"].str.lower().str.contains(q, regex=False)
            | alias_df["Recognized Aliases"].str.lower().str.contains(q, regex=False)
        ]
    st.dataframe(
        alias_df,
        width="stretch",
        hide_index=True,
        height=260,
        column_config={
            "Canonical Skill": st.column_config.TextColumn("Canonical Skill", width="medium"),
            "Domain": st.column_config.TextColumn("Domain", width="small"),
            "Recognized Aliases": st.column_config.TextColumn("Recognized Aliases", width="large"),
        },
    )

    with st.expander("Try Live Skill Extraction on Sample Text", expanded=False):
        sample_snippet = st.text_input(
            "Paste a short resume/JD line to preview extracted canonical skills",
            key="skill_tester_input",
            placeholder="e.g., Built REST APIs with Python, sklearn, k8s, postgres, and tf",
        )
        if clean_text(sample_snippet):
            detected = extract_skills(sample_snippet, include_unlisted=True)
            if detected:
                pills = "".join(f'<span class="skill-pill-match">{s}</span>' for s in detected)
                st.markdown(f'<div class="skill-wrap">{pills}</div>', unsafe_allow_html=True)
            else:
                st.caption("No canonical or capitalized technical skills detected in that snippet yet.")

    st.subheader("How TalentMatch Evaluates Candidates")
    guides = [
        (
            "1. Mandatory vs. Preferred Requirements",
            "Skills listed under Required/Must-have carry higher weight than Preferred/Nice-to-have skills. Missing mandatory skills reduce suitability faster than missing optional ones.",
        ),
        (
            "2. Missing Info vs. Confirmed Mismatch",
            "If years of experience or education degree are omitted from a resume, TalentMatch flags them as unverified missing details instead of automatically rejecting the candidate.",
        ),
        (
            "3. 0–100 Matching Index Bands",
            "Suitable profiles score 70–100, Partially Suitable profiles (adjacent skills or minor experience gaps) score 40–69, and Unsuitable profiles score 0–39.",
        ),
    ]
    for title, desc in guides:
        st.markdown(
            f'<div class="finding-card"><div class="finding-title">{title}</div>'
            f'<div class="finding-desc">{desc}</div></div>',
            unsafe_allow_html=True,
        )


def _render_ats_checker_tab(tokens: Dict[str, str]) -> None:
    st.markdown(
        "Audit your resume for **ATS (Applicant Tracking System)** readiness across formatting, structure, quantified impact, and optional target job keywords."
    )

    ats_bank = _get_department_jd_bank()
    ats_depts = ["All Departments"] + list(ats_bank.keys())

    with st.container(border=True):
        c_dept, c_preset, c_load, c_clear = st.columns([1.2, 2.0, 1.1, 0.7])
        with c_dept:
            ats_dept = st.selectbox(
                "Department",
                ats_depts,
                key="ats_dept_select",
                label_visibility="collapsed",
            )
        ats_roles = _get_roles_for_department(ats_bank, ats_dept)
        with c_preset:
            ats_preset = st.selectbox(
                "Optional Target Job Description",
                list(ats_roles.keys()) or ["None"],
                key="ats_preset_select",
                label_visibility="collapsed",
            )
        ats_jd_notice: str | None = None
        with c_load:
            if st.button("Fill Target JD (Optional)", key="ats_load_jd_btn", width="stretch"):
                if ats_preset in ats_roles:
                    st.session_state["ats_jd_input"] = ats_roles[ats_preset]
                    st.session_state.pop("last_ats_result", None)
                    ats_jd_notice = f"Loaded **{ats_preset}** Job Description for keyword checking."
        with c_clear:
            if st.button("Clear", key="ats_clear_btn", width="stretch"):
                st.session_state["ats_resume_input"] = ""
                st.session_state["ats_jd_input"] = ""
                st.session_state.pop("last_ats_pdf_name", None)
                st.session_state.pop("last_ats_result", None)
                st.toast("Cleared ATS Checker inputs.")
        if ats_jd_notice:
            st.success(ats_jd_notice)

    a_left, a_right = st.columns(2, gap="large")
    with a_left:
        with st.container(border=True):
            st.markdown(
                '<div class="card-header-row"><strong style="font-size:1.08rem;">Your Resume (Required)</strong>'
                '<span class="card-tag">PDF or Text</span></div>',
                unsafe_allow_html=True,
            )
            ats_pdf = st.file_uploader(
                "Upload Resume PDF for ATS Audit",
                type=["pdf"],
                key="ats_pdf_uploader",
                help="Selectable text is verified locally via PyPDF.",
            )
            if ats_pdf is not None:
                extracted_ats, pdf_err = extract_text_from_pdf(ats_pdf.getvalue())
                if pdf_err:
                    st.warning(pdf_err)
                    st.session_state.pop("last_ats_result", None)
                else:
                    is_resume, doc_reason = validate_resume_document(extracted_ats)
                    st.session_state["ats_resume_input"] = extracted_ats
                    st.session_state["last_ats_pdf_name"] = ats_pdf.name
                    if not is_resume:
                        st.warning(f"Uploaded file `{ats_pdf.name}` does not look like a resume: {doc_reason}")
                        st.session_state.pop("last_ats_result", None)
                    else:
                        st.success(f"Loaded `{ats_pdf.name}` ({len(extracted_ats)} chars) — ATS text readable.")
            elif st.session_state.get("last_ats_pdf_name"):
                st.session_state["ats_resume_input"] = ""
                st.session_state.pop("last_ats_pdf_name", None)
                st.session_state.pop("last_ats_result", None)

            ats_resume_text = st.text_area(
                "Resume Text for ATS Check",
                key="ats_resume_input",
                height=210,
                placeholder="Upload a resume PDF above OR paste your resume text here...",
            )

    with a_right:
        with st.container(border=True):
            st.markdown(
                '<div class="card-header-row"><strong style="font-size:1.08rem;">Target Job Description (Optional)</strong>'
                '<span class="card-tag">Keyword Match</span></div>',
                unsafe_allow_html=True,
            )
            ats_jd_text = st.text_area(
                "Target JD Keywords (Leave blank for general ATS check)",
                key="ats_jd_input",
                height=288,
                placeholder="Optional: Paste a target job description to check matched vs. missing ATS keywords...",
            )

    if st.button("Check ATS Score", type="primary", width="stretch"):
        if not clean_text(ats_resume_text):
            st.session_state.pop("last_ats_result", None)
            st.error("No resume provided. Please upload a PDF resume or paste your resume text first.")
            return
        is_resume, doc_reason = validate_resume_document(ats_resume_text)
        if not is_resume:
            st.session_state.pop("last_ats_result", None)
            st.error(
                f"Uploaded content does not appear to be a valid resume: {doc_reason} "
                "Please upload an actual resume PDF or paste resume text."
            )
            return

        with st.spinner("Running ATS structure, impact, formatting, and keyword audit..."):
            ats_res = compute_ats_score(ats_resume_text, ats_jd_text, is_selectable_pdf=True)

        st.session_state["last_ats_result"] = ats_res
        ats_hist: List[Dict[str, Any]] = st.session_state.setdefault("ats_history", [])
        cand_head = clean_text(ats_resume_text).splitlines()[0][:45]
        jd_head = clean_text(ats_jd_text).splitlines()[0][:45] if clean_text(ats_jd_text) else "General ATS Audit"
        ats_hist.insert(0, {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Candidate": cand_head,
            "Target Role": jd_head,
            "Score": ats_res["ats_score"],
            "Verdict": ats_res["verdict"],
            "Words": ats_res["word_count"],
        })
        st.session_state["ats_history"] = ats_hist[:10]

    if "last_ats_result" in st.session_state and clean_text(ats_resume_text):
        ats = st.session_state["last_ats_result"]
        st.markdown(
            f"""
            <div class="result-hero">
                <div class="score-ring-wrap">
                    {_score_ring_svg(ats['ats_score'], ats['verdict'], tokens)}
                    <div>
                        <div class="kpi-label">ATS Readiness Verdict</div>
                        <div style="margin-top:0.35rem;">{_suitability_badge_html(ats['verdict'])}</div>
                        <div class="kpi-sub" style="margin-top:0.4rem;">{"JD-Targeted Audit" if ats['jd_checked'] else "General Resume Audit"}</div>
                    </div>
                </div>
                <div class="result-meta">
                    <div class="meta-grid">
                        <div class="mini-stat">
                            <div class="mini-stat-label">Word Count</div>
                            <div class="mini-stat-val">{ats['word_count']} words</div>
                        </div>
                        <div class="mini-stat">
                            <div class="mini-stat-label">Core Sections</div>
                            <div class="mini-stat-val">{ats['section_count']} / 4 detected</div>
                        </div>
                        <div class="mini-stat">
                            <div class="mini-stat-label">Skills Extracted</div>
                            <div class="mini-stat-val">{len(ats['detected_skills'])} skills</div>
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        r_left, r_right = st.columns([1.15, 1], gap="large")
        with r_left:
            with st.container(border=True):
                st.markdown("**ATS Scorecard Breakdown (%)**")
                bdf = pd.DataFrame(ats["breakdown"])
                st.altair_chart(
                    _styled_bar_chart(bdf, "Category", "Pct", tokens, color=tokens["primary"], height=230),
                    width="stretch",
                )
                for row in ats["breakdown"]:
                    st.caption(f"**{row['Category']}:** {row['Score']} / {row['Max']} pts ({row['Pct']}%)")

        with r_right:
            with st.container(border=True):
                st.markdown("**Keyword & Skill Audit**")
                if ats["jd_checked"]:
                    st.caption("Matched Target JD Keywords")
                    if ats["matched_keywords"]:
                        pills = "".join(f'<span class="skill-pill-match">{s}</span>' for s in ats["matched_keywords"])
                        st.markdown(f'<div class="skill-wrap">{pills}</div>', unsafe_allow_html=True)
                    else:
                        st.info("No target JD skills detected yet.")

                    st.caption("Missing Target JD Keywords (Add Only Genuine Skills)")
                    if ats["missing_keywords"]:
                        pills = "".join(f'<span class="skill-pill-missing">{s}</span>' for s in ats["missing_keywords"])
                        st.markdown(f'<div class="skill-wrap">{pills}</div>', unsafe_allow_html=True)
                    else:
                        st.success("All detected JD keywords are present in your resume.")
                else:
                    st.caption("Detected Resume Skills")
                    if ats["detected_skills"]:
                        pills = "".join(f'<span class="skill-pill-match">{s}</span>' for s in ats["detected_skills"])
                        st.markdown(f'<div class="skill-wrap">{pills}</div>', unsafe_allow_html=True)
                    else:
                        st.warning("No canonical technical skills detected yet.")

        c_pass, c_tips = st.columns(2, gap="large")
        with c_pass:
            with st.container(border=True):
                st.markdown("**Passed ATS Checks**")
                if ats["passed_checks"]:
                    for item in ats["passed_checks"]:
                        st.success(item)
                else:
                    st.caption("No checks passed yet.")
        with c_tips:
            with st.container(border=True):
                st.markdown("**Actionable Fixes to Improve ATS Score**")
                if ats["improvement_tips"]:
                    for tip in ats["improvement_tips"]:
                        st.warning(tip)
                else:
                    st.success("Great job! Your resume passes all ATS checks cleanly.")

        report_txt = (
            f"ATS Score: {ats['ats_score']}/100 ({ats['verdict']})\n"
            f"Word Count: {ats['word_count']} | Core Sections: {ats['section_count']}/4\n"
            f"Detected Skills: {', '.join(ats['detected_skills']) or 'None'}\n"
            + (f"Missing JD Keywords: {', '.join(ats['missing_keywords']) or 'None'}\n" if ats["jd_checked"] else "")
            + "\nPassed:\n- "
            + ("\n- ".join(ats["passed_checks"]) or "None")
            + "\n\nImprovements:\n- "
            + ("\n- ".join(ats["improvement_tips"]) or "None")
        )
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download ATS Report (JSON)",
                data=json.dumps(ats, indent=2),
                file_name="ats_audit_report.json",
                mime="application/json",
                width="stretch",
            )
        with d2:
            st.download_button(
                "Download ATS Summary (TXT)",
                data=report_txt,
                file_name="ats_audit_summary.txt",
                mime="text/plain",
                width="stretch",
            )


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
        <div id="top" class="hero-banner">
            <div class="hero-left">
                <a href="?" class="hero-brand-link" title="TalentMatch AI Home">
                    <div class="hero-logo">TM</div>
                    <div>
                        <h1 class="hero-title">TalentMatch AI</h1>
                        <div class="hero-sub">
                            Intelligent Candidate–Job Suitability &amp; Requirement Alignment Platform
                        </div>
                    </div>
                </a>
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

    single_count = len(st.session_state.get("eval_history", []))
    batch_count = len(st.session_state.get("batch_history", []))
    ats_count = len(st.session_state.get("ats_history", []))
    total_screened = single_count + batch_count + ats_count

    with st.sidebar:
        st.header("Platform Menu")
        st.markdown(
            """
            - **Candidate Evaluator:** Score a single PDF/text resume against any job description.
            - **Batch Shortlist Ranking:** Rank multiple PDF or `---`-separated resumes at once.
            - **ATS Score Checker:** Audit resume formatting, sections, impact metrics & JD keywords.
            - **Skill Guide & Session Insights:** Track session activity and search normalized skill aliases.
            """
        )

        st.divider()
        st.subheader("Your Private Session")
        st.markdown(
            f"""
            <div class="sidebar-stat-box">
                <strong>{total_screened}</strong> evaluation(s) in your browser<br/>
                <span style="opacity:0.8;">Single: {single_count} • Batch: {batch_count} • ATS: {ats_count}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Private to your current tab only — clears automatically when closed.")
        if total_screened > 0 and st.button("Clear Session History", key="sidebar_clear_history", width="stretch"):
            st.session_state.pop("eval_history", None)
            st.session_state.pop("batch_history", None)
            st.session_state.pop("ats_history", None)
            st.toast("Cleared session screening history.")
            st.rerun()

        st.divider()
        st.subheader("Scoring Policy")
        st.markdown(
            """
            - **0–100 Matching Index** derived from calibrated model probabilities:
              - **Suitable:** 70–100
              - **Partially Suitable:** 40–69
              - **Unsuitable:** 0–39
            - **Missing vs. Mismatch:** Unstated experience or degree is flagged as *unverified missing information*, never penalized as a confirmed failure.
            """
        )

        st.divider()
        st.subheader("Resume Readiness Checklist")
        st.markdown(
            """
            - Use selectable-text **PDF** (non-scanned) or plain text.
            - Include **Skills**, **Experience**, **Education**, or **Projects** sections.
            - Separate **Mandatory** vs. **Preferred** skills clearly in the Job Description.
            - Non-resume documents (invoices, assignments, job descriptions) are automatically flagged.
            """
        )

        st.divider()
        st.subheader("Developer & Contact")
        st.markdown(
            "Built by **Umesh C K**  \n"
            "[GitHub Profile](https://github.com/umesh512k) • "
            "[Repository](https://github.com/Umesh512k/TalentMatch-resume-job-suitability)  \n"
            "Email: [umeshck512@gmail.com](mailto:umeshck512@gmail.com)"
        )

    req_page = st.query_params.get("page", "")
    if req_page and str(req_page).lower() not in {"home", "evaluator", "batch", "ats", "insights"}:
        st.error(f"404 — Page Not Found: `?page={req_page}` does not exist.")
        st.markdown(
            "The requested view could not be found. Return to the main TalentMatch AI workspace below."
        )
        if st.button("Back to TalentMatch Home", type="primary"):
            st.query_params.clear()
            st.rerun()
    else:
        tab_eval, tab_batch, tab_ats, tab_insights = st.tabs([
            "Candidate Evaluator",
            "Batch Shortlist Ranking",
            "ATS Score Checker",
            "Skill Guide & Session Insights",
        ])
        with tab_eval:
            _render_single_screener_tab(tokens)
        with tab_batch:
            _render_batch_screener_tab(tokens)
        with tab_ats:
            _render_ats_checker_tab(tokens)
        with tab_insights:
            _render_insights_tab(tokens)

    current_year = datetime.now().year
    st.markdown(
        f"""
        <div class="app-footer">
            <span>&copy; {current_year} TalentMatch AI • Built by Umesh C K</span>
            <span>
                <a href="https://github.com/Umesh512k/TalentMatch-resume-job-suitability" target="_blank" rel="noopener">GitHub</a>
                &nbsp;•&nbsp;
                <a href="mailto:umeshck512@gmail.com">Email</a>
                &nbsp;•&nbsp;
                <a href="#top">Back to Top</a>
                &nbsp;•&nbsp;
                Local Offline Inference
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
