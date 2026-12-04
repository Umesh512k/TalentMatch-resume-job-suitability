"""ATS (Applicant Tracking System) resume readiness and keyword alignment scoring."""

from __future__ import annotations

import re
from typing import Any, Dict, List

from src.preprocessing import (
    clean_text,
    extract_jd_requirements,
    extract_resume_profile,
)

ACTION_VERBS = {
    "achieved", "analyzed", "architected", "automated", "built", "collaborated",
    "created", "debugged", "delivered", "deployed", "designed", "developed",
    "engineered", "evaluated", "implemented", "improved", "integrated", "launched",
    "led", "managed", "migrated", "monitored", "optimized", "prototyped",
    "reduced", "researched", "scaled", "streamlined", "tested", "trained",
}

SECTION_PATTERNS: Dict[str, re.Pattern[str]] = {
    "Summary / Profile": re.compile(r"\b(?:summary|professional summary|objective|career objective|profile)\b", re.I),
    "Education": re.compile(r"\b(?:education|academic background|qualification|coursework)\b", re.I),
    "Skills": re.compile(r"\b(?:skills|technical skills|core competencies|technologies)\b", re.I),
    "Experience / Projects": re.compile(r"\b(?:experience|work history|employment|internship|projects)\b", re.I),
}


def compute_ats_score(
    resume_text: str,
    jd_text: str | None = None,
    is_selectable_pdf: bool = True,
) -> Dict[str, Any]:
    """Compute a 0-100 ATS Readiness Score across 5 transparent dimensions."""
    cleaned_res = clean_text(resume_text)
    cleaned_jd = clean_text(jd_text)
    low = cleaned_res.lower()
    words = re.findall(r"[A-Za-z0-9+#./-]+", cleaned_res)
    word_count = len(words)

    profile = extract_resume_profile(cleaned_res)
    detected_skills: List[str] = profile["skills"]

    passed: List[str] = []
    tips: List[str] = []

    # 1. Contact & Links (15 pts)
    has_email = bool(re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", cleaned_res))
    has_phone = bool(re.search(r"(?:\+?\d[\d\s\-()]{7,}\d)", cleaned_res))
    has_links = bool(re.search(r"(?:linkedin\.com|github\.com|portfolio)", low))
    contact_pts = (5 if has_email else 0) + (5 if has_phone else 0) + (5 if has_links else 0)
    if has_email and has_phone:
        passed.append("Email and phone number detected cleanly.")
    else:
        if not has_email:
            tips.append("Add a clear, plain-text email address in your header.")
        if not has_phone:
            tips.append("Include a standard phone number so ATS contact parsers extract it.")
    if has_links:
        passed.append("Developer/professional links (GitHub, LinkedIn, or Portfolio) detected.")
    else:
        tips.append("Add clickable GitHub or LinkedIn profile links.")

    # 2. Essential ATS Section Structure (20 pts)
    found_sections = [name for name, pat in SECTION_PATTERNS.items() if pat.search(cleaned_res)]
    missing_sections = [name for name in SECTION_PATTERNS if name not in found_sections]
    section_pts = min(20, len(found_sections) * 5)
    if not missing_sections:
        passed.append("All 4 core ATS sections detected (Summary, Education, Skills, Experience/Projects).")
    else:
        tips.append(f"Add standard section heading(s): {', '.join(missing_sections)}.")

    # 3. Action Verbs & Quantified Impact (20 pts)
    found_verbs = {v for v in ACTION_VERBS if re.search(rf"\b{re.escape(v)}\b", low)}
    verb_pts = min(10, len(found_verbs) * 2)
    metrics = re.findall(r"(?:\b\d+(?:\.\d+)?\s*%|\b\d{1,3}(?:,\d{3})+|\$\d+|\b\d+(?:\.\d+)?x\b|\b\d+\+?\s*(?:years|yrs|tests|models|pairs|users|ms|s)\b)", low)
    metric_pts = min(10, len(metrics) * 3 + (1 if len(metrics) >= 3 else 0))
    impact_pts = verb_pts + metric_pts
    if len(found_verbs) >= 5:
        passed.append(f"Strong action-oriented phrasing ({len(found_verbs)} distinct engineering/impact verbs).")
    else:
        tips.append("Start bullet points with strong action verbs (e.g., Built, Engineered, Deployed, Tested, Optimized).")
    if len(metrics) >= 3:
        passed.append(f"Quantified achievements detected ({len(metrics)} measurable metric cues).")
    else:
        tips.append("Add measurable metrics to your bullets (e.g., accuracy %, dataset size, test count, latency, or user impact).")

    # 4. Formatting, Readability & Length Balance (20 pts)
    if 180 <= word_count <= 900:
        len_pts = 10
        passed.append(f"Ideal resume length for 1–2 pages ({word_count} words).")
    elif 100 <= word_count < 180 or 900 < word_count <= 1250:
        len_pts = 6
        tips.append(
            f"Resume length is {word_count} words; aim for 180–900 words for concise 1-page ATS readability."
        )
    else:
        len_pts = 3
        tips.append(
            f"Resume word count ({word_count}) is outside the typical 180–900 word ATS sweet spot."
        )

    bullet_lines = sum(
        1 for line in cleaned_res.splitlines() if re.match(r"^\s*(?:[•\-\*]|\d+\.)\s+", line)
    )
    bullet_pts = 5 if bullet_lines >= 3 else (3 if bullet_lines >= 1 else 0)
    if bullet_lines >= 3:
        passed.append(f"Clean bullet formatting detected ({bullet_lines} bullet items).")
    else:
        tips.append("Use concise bullet points under Projects and Experience for easier ATS scanning.")

    pdf_pts = 5 if is_selectable_pdf else 0
    if is_selectable_pdf:
        passed.append("Text is cleanly machine-readable and ATS-parseable.")
    else:
        tips.append("Export your resume with selectable text rather than scanned images.")
    format_pts = len_pts + bullet_pts + pdf_pts

    # 5. Skills & Optional Job Description Keyword Alignment (25 pts)
    matched_keywords: List[str] = []
    missing_keywords: List[str] = []
    if cleaned_jd:
        jd_reqs = extract_jd_requirements(cleaned_jd)
        res_lower = {s.lower(): s for s in detected_skills}
        jd_all = jd_reqs["all_skills"]
        jd_mand = jd_reqs["mandatory_skills"]

        matched_keywords = [s for s in jd_all if s.lower() in res_lower]
        missing_keywords = [s for s in jd_all if s.lower() not in res_lower]

        mand_cov = (
            sum(1 for s in jd_mand if s.lower() in res_lower) / max(1, len(jd_mand))
            if jd_mand
            else 1.0
        )
        all_cov = len(matched_keywords) / max(1, len(jd_all)) if jd_all else 0.7

        exp_ok = (
            jd_reqs["required_experience_years"] is None
            or (
                profile["experience_years"] is not None
                and profile["experience_years"] >= jd_reqs["required_experience_years"]
            )
        )
        edu_ok = (
            jd_reqs["required_education_rank"] < 0
            or profile["education_rank"] >= jd_reqs["required_education_rank"]
        )
        keyword_pts = round(14 * mand_cov + 7 * all_cov + (2 if exp_ok else 0) + (2 if edu_ok else 0))

        if not missing_keywords and jd_all:
            passed.append(f"Matched all {len(jd_all)} target Job Description keywords.")
        elif missing_keywords:
            tips.append(f"Consider adding genuine JD skills you know: {', '.join(missing_keywords[:8])}.")
    else:
        skill_pts = min(15, round(len(detected_skills) * 1.8))
        exp_edu_pts = (5 if profile["experience_years"] is not None else 2) + (5 if profile["education_rank"] >= 0 else 0)
        keyword_pts = min(25, skill_pts + exp_edu_pts)
        matched_keywords = detected_skills
        if len(detected_skills) >= 6:
            passed.append(f"Strong recognized skill density ({len(detected_skills)} technical/domain skills found).")
        else:
            tips.append("List at least 6+ concrete technical skills and tools in your Technical Skills section.")

    ats_score = max(0, min(100, int(contact_pts + section_pts + impact_pts + format_pts + keyword_pts)))
    if ats_score >= 80:
        verdict = "ATS Ready"
    elif ats_score >= 55:
        verdict = "Needs Minor Fixes"
    else:
        verdict = "Needs Rework"

    breakdown = [
        {"Category": "Contact & Links", "Score": contact_pts, "Max": 15, "Pct": round(contact_pts / 15 * 100, 1)},
        {"Category": "Section Structure", "Score": section_pts, "Max": 20, "Pct": round(section_pts / 20 * 100, 1)},
        {"Category": "Impact & Metrics", "Score": impact_pts, "Max": 20, "Pct": round(impact_pts / 20 * 100, 1)},
        {"Category": "Format & Length", "Score": format_pts, "Max": 20, "Pct": round(format_pts / 20 * 100, 1)},
        {"Category": "Skills & Keywords", "Score": keyword_pts, "Max": 25, "Pct": round(keyword_pts / 25 * 100, 1)},
    ]

    return {
        "ats_score": ats_score,
        "verdict": verdict,
        "jd_checked": bool(cleaned_jd),
        "word_count": word_count,
        "section_count": len(found_sections),
        "found_sections": found_sections,
        "missing_sections": missing_sections,
        "detected_skills": detected_skills,
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "breakdown": breakdown,
        "passed_checks": passed,
        "improvement_tips": tips,
    }
