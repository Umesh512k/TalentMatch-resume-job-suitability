"""Text cleaning, skill alias normalization, and structured resume/JD extraction.

Distinguishes clearly between missing information (None / Unknown) and confirmed
mismatches (e.g., 0-1 years stated when 4+ years are required).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

# Canonical skill -> recognized surface aliases (case-insensitive matching)
SKILL_SYNONYMS: Dict[str, List[str]] = {
    "Python": ["python", "python 3", "python3", "py"],
    "Java": ["java", "core java", "java 17", "java 11", "java 8", "jdk"],
    "JavaScript": ["javascript", "js", "es6", "es6+"],
    "TypeScript": ["typescript", "ts"],
    "SQL": ["sql", "postgresql", "postgres", "mysql", "t-sql", "sqlite", "pl/sql"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Scikit-learn": ["scikit-learn", "sklearn", "scikit learn", "scikit-learn"],
    "Machine Learning": ["machine learning", "ml", "statistical learning"],
    "Deep Learning": ["deep learning", "dl", "neural networks", "neural network"],
    "Natural Language Processing": ["natural language processing", "nlp", "text mining"],
    "TensorFlow": ["tensorflow", "tf"],
    "PyTorch": ["pytorch", "torch"],
    "XGBoost": ["xgboost"],
    "Statistics": ["statistics", "statistical analysis", "probability & statistics", "probability and statistics"],
    "Data Visualization": ["data visualization", "matplotlib", "seaborn", "plotly"],
    "Power BI": ["power bi", "powerbi"],
    "Tableau": ["tableau", "tableau desktop"],
    "Excel": ["excel", "microsoft excel", "ms excel", "advanced excel"],
    "Django": ["django", "django rest framework", "drf"],
    "Flask": ["flask", "python flask"],
    "FastAPI": ["fastapi", "fast api"],
    "Spring Boot": ["spring boot", "spring mvc", "spring framework", "spring"],
    "Hibernate": ["hibernate", "jpa"],
    "React": ["react", "react.js", "reactjs"],
    "Node.js": ["node.js", "nodejs", "express.js", "expressjs"],
    "HTML/CSS": ["html/css", "html5 & css3", "html5", "css3", "html, css", "html", "css"],
    "Git": ["git", "github", "gitlab"],
    "Docker": ["docker", "docker compose", "containers", "containerization"],
    "Kubernetes": ["kubernetes", "k8s"],
    "AWS": ["aws", "amazon web services", "ec2/s3", "ec2", "s3"],
    "REST APIs": ["rest apis", "restful apis", "rest api", "restful api", "api development"],
    "Microservices": ["microservices", "microservice architecture"],
    "CI/CD": ["ci/cd", "cicd", "github actions", "jenkins"],
    "Linux": ["linux", "ubuntu", "unix shell", "bash"],
    "Data Structures & Algorithms": ["data structures & algorithms", "data structures and algorithms", "dsa", "algorithms", "data structures"],
    "System Design": ["system design", "distributed systems"],
    "MLOps": ["mlops", "mlflow", "model deployment"],
    "Spark": ["apache spark", "pyspark", "spark"],
    "C++": ["c++"],
    "C#": ["c#"],
    "Go": ["golang"],
    "Rust": ["rust"],
    "R": ["r programming", "rstudio"],
}

# Build reverse lookup sorted longest-first for single-pass deterministic matching
_ALIAS_PAIRS: List[Tuple[str, str]] = []
_ALIAS_TO_CANONICAL: Dict[str, str] = {}
for canonical, aliases in SKILL_SYNONYMS.items():
    for alias in aliases:
        low = alias.lower()
        _ALIAS_PAIRS.append((low, canonical))
        _ALIAS_TO_CANONICAL[low] = canonical
_ALIAS_PAIRS.sort(key=lambda x: len(x[0]), reverse=True)

_COMBINED_ALIAS_RE = re.compile(
    r"(?<![a-z0-9+#.])(?:"
    + "|".join(re.escape(alias) for alias, _ in _ALIAS_PAIRS)
    + r")(?![a-z0-9+#.])",
    re.IGNORECASE,
)

EDU_RANK: Dict[str, int] = {
    "Unknown": -1,
    "Diploma": 1,
    "Bachelors": 2,
    "Masters": 3,
    "PhD": 4,
}

TECH_EDU_KEYWORDS = (
    "computer science", "information technology", "software", "data science",
    "artificial intelligence", "machine learning", "mathematics", "statistics",
    "engineering", "b.tech", "b.e.", "m.tech", "mca", "bca", "computing",
    "electronics", "ece", "cse", "it",
)

NON_TECH_EDU_KEYWORDS = (
    "history", "commerce", "b.com", "literature", "fine arts", "sociology",
    "political science", "philosophy", "arts",
)


def clean_text(text: str | None) -> str:
    """Normalize whitespace and formatting artifacts while keeping technical symbols."""
    if not isinstance(text, str):
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[\t\x00-\x08\x0b\x0c\x0e-\x1f]", " ", cleaned)
    cleaned = re.sub(r"[ ]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def normalize_for_matching(text: str | None) -> str:
    """Lowercase normalized representation for robust regex and TF-IDF matching."""
    cleaned = clean_text(text).lower()
    cleaned = cleaned.replace("&", " & ")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _extract_unlisted_tokens_from_skill_lines(text: str) -> List[str]:
    """Capture explicit unlisted skills from structured 'Skills:' or 'Requirements:' lines."""
    found: List[str] = []
    patterns = [
        r"(?:technical\s+skills|skills\s+inventory|core\s+skills|key\s+skills|tools\s*(?:&|and)\s*software|skills|mandatory\s+requirements|requisites|must[- ]have\s+skills(?:\s+include)?|preferred\s+skills|good\s+to\s+have(?:\s*/\s*preferred\s+skills)?|nice\s+to\s+have\s+skills)\s*[:\-]+\s*([^\n.]+)",
    ]
    stopwords = {
        "and", "or", "with", "in", "of", "the", "a", "an", "for", "to", "include",
        "including", "none", "specified", "experience", "years", "required",
    }
    for pat in patterns:
        for match in re.finditer(pat, text, flags=re.IGNORECASE):
            segment = match.group(1)
            for raw_item in re.split(r"[,/|;]+", segment):
                token = raw_item.strip(" .:-*")
                if not token or len(token) > 35:
                    continue
                low = token.lower()
                if low in stopwords or low.isdigit():
                    continue
                # Only treat as an extra unknown skill if it doesn't match a canonical alias
                matched_known = low in _ALIAS_TO_CANONICAL or bool(_COMBINED_ALIAS_RE.fullmatch(low))
                if not matched_known and re.search(r"[a-zA-Z]{2,}", token):
                    # Filter out descriptive phrases > 3 words
                    if len(token.split()) <= 3:
                        found.append(token)
    # Deduplicate preserving order (case-insensitive)
    seen: Set[str] = set()
    unique: List[str] = []
    for item in found:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def extract_skills(text: str | None, include_unlisted: bool = True) -> List[str]:
    """Extract canonicalized technical skills (and optionally unlisted explicit skills)."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    matched: List[str] = []
    seen: Set[str] = set()
    for m in _COMBINED_ALIAS_RE.finditer(cleaned):
        canonical = _ALIAS_TO_CANONICAL.get(m.group(0).lower())
        if canonical and canonical not in seen:
            seen.add(canonical)
            matched.append(canonical)

    if include_unlisted:
        for extra in _extract_unlisted_tokens_from_skill_lines(cleaned):
            if extra.lower() not in {s.lower() for s in matched}:
                matched.append(extra)
    return matched


def extract_experience_years(text: str | None) -> Optional[float]:
    """Extract numeric years of experience from text; return None if unstated."""
    cleaned = normalize_for_matching(text)
    if not cleaned:
        return None

    # Check explicit range like "0-1 years" or "2-4 years" -> take lower bound
    range_match = re.search(
        r"\b(\d+(?:\.\d+)?)\s*[-–to]+\s*(\d+(?:\.\d+)?)\s*(?:\+?\s*)?(?:years?|yrs?)\b",
        cleaned,
    )
    if range_match:
        return float(range_match.group(1))

    # Months e.g. "18 months experience"
    months_match = re.search(
        r"\b(\d+(?:\.\d+)?)\s*months?\s*(?:of\s+)?(?:internship|work|industry|relevant)?\s*(?:experience|exp)?\b",
        cleaned,
    )
    if months_match:
        return round(float(months_match.group(1)) / 12.0, 2)

    # Standard numeric years patterns
    year_patterns = [
        r"(?:at\s+least|minimum|min|over|more\s+than)\s+(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
        r"(?:experience(?:\s+required|\s+summary)?\s*[:\-]*\s*(?:total\s+work\s+experience\s*[:\-]*)?)\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
        r"\b(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:relevant\s+|professional\s+|industry\s+|work\s+)?(?:experience|exp)?",
    ]
    candidates: List[float] = []
    for pat in year_patterns:
        for m in re.finditer(pat, cleaned):
            val = float(m.group(1))
            if 0.0 <= val <= 40.0:
                candidates.append(val)
    if candidates:
        return max(candidates)

    if re.search(r"\b(?:fresher|freshers\s+welcome|entry[- ]level|no\s+prior\s+experience)\b", cleaned):
        return 0.0

    return None


def extract_education(text: str | None) -> Tuple[int, str, Optional[bool]]:
    """Extract highest qualification rank, label, and whether field looks technical.

    Returns (rank, label, is_tech_relevant) where rank=-1 and label='Unknown'
    when qualification is not mentioned in the text.
    """
    cleaned = normalize_for_matching(text)
    if not cleaned:
        return -1, "Unknown", None

    rank = -1
    label = "Unknown"

    if re.search(r"\b(?:ph\.?\s*d\.?|doctorate|doctoral)\b", cleaned):
        rank, label = EDU_RANK["PhD"], "PhD"
    elif re.search(r"\b(?:m\.?\s*tech|m\.?\s*sc|mca|m\.?\s*e\.?|master(?:'s|s)?(?:\s+of|\s+in)?|post[- ]?graduate)\b", cleaned):
        rank, label = EDU_RANK["Masters"], "Masters"
    elif re.search(r"\b(?:b\.?\s*tech|b\.?\s*e\.?|b\.?\s*sc|b\.?\s*a\.?|b\.?\s*com|bca|bachelor(?:'s|s)?(?:\s+of|\s+in)?|undergraduate)\b", cleaned):
        rank, label = EDU_RANK["Bachelors"], "Bachelors"
    elif re.search(r"\b(?:diploma|polytechnic|associate\s+degree)\b", cleaned):
        rank, label = EDU_RANK["Diploma"], "Diploma"

    if rank == -1:
        return -1, "Unknown", None

    has_tech = any(kw in cleaned for kw in TECH_EDU_KEYWORDS)
    has_non_tech = any(kw in cleaned for kw in NON_TECH_EDU_KEYWORDS)
    if has_tech:
        is_tech: Optional[bool] = True
    elif has_non_tech:
        is_tech = False
    else:
        is_tech = None

    return rank, label, is_tech


def extract_jd_requirements(jd_text: str | None) -> Dict[str, Any]:
    """Parse mandatory skills, optional skills, required experience, and education from JD."""
    cleaned = clean_text(jd_text)
    if not cleaned:
        return {
            "mandatory_skills": [],
            "optional_skills": [],
            "all_skills": [],
            "required_experience_years": None,
            "required_education_rank": -1,
            "required_education_label": "Unknown",
        }

    mandatory_chunks: List[str] = []
    optional_chunks: List[str] = []

    # Line-by-line or sentence-by-sentence cue separation
    segments = re.split(r"(?:\n+|(?<=[.!?])\s+)", cleaned)
    for seg in segments:
        low = seg.lower()
        if any(k in low for k in ("good to have", "nice to have", "preferred skill", "optional", "bonus")):
            optional_chunks.append(seg)
        elif any(k in low for k in ("mandatory", "must-have", "must have", "required skill", "requirements")):
            mandatory_chunks.append(seg)

    mandatory_skills = extract_skills("\n".join(mandatory_chunks), include_unlisted=True) if mandatory_chunks else []
    optional_skills = extract_skills("\n".join(optional_chunks), include_unlisted=True) if optional_chunks else []

    all_skills = extract_skills(cleaned, include_unlisted=True)
    # Fallback for free-form JDs without explicit "Mandatory:" headings
    if not mandatory_skills:
        opt_lower = {s.lower() for s in optional_skills}
        mandatory_skills = [s for s in all_skills if s.lower() not in opt_lower]
    else:
        mand_lower = {s.lower() for s in mandatory_skills}
        optional_skills = [s for s in optional_skills if s.lower() not in mand_lower]
        # Any skill in full JD neither mandatory nor optional goes to optional
        known_lower = mand_lower | {s.lower() for s in optional_skills}
        for s in all_skills:
            if s.lower() not in known_lower:
                optional_skills.append(s)

    req_exp = extract_experience_years(cleaned)
    req_edu_rank, req_edu_label, _ = extract_education(cleaned)

    return {
        "mandatory_skills": mandatory_skills,
        "optional_skills": optional_skills,
        "all_skills": all_skills,
        "required_experience_years": req_exp,
        "required_education_rank": req_edu_rank,
        "required_education_label": req_edu_label,
    }


def extract_resume_profile(resume_text: str | None) -> Dict[str, Any]:
    """Extract skills, experience, and qualification signals from raw resume text."""
    cleaned = clean_text(resume_text)
    skills = extract_skills(cleaned, include_unlisted=True)
    exp_years = extract_experience_years(cleaned)
    edu_rank, edu_label, edu_tech_relevant = extract_education(cleaned)
    return {
        "skills": skills,
        "experience_years": exp_years,
        "education_rank": edu_rank,
        "education_label": edu_label,
        "education_tech_relevant": edu_tech_relevant,
    }


def validate_resume_document(text: str | None) -> Tuple[bool, str]:
    """Check whether extracted PDF or pasted text plausibly represents a candidate resume.

    Returns (is_valid, reason). Allows short/minimal resumes that contain genuine role,
    experience, education, or skill evidence while flagging invoices, assignments,
    job descriptions, legal/travel docs, or unrelated prose.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return False, "No readable text was found in the document."

    words = re.findall(r"[A-Za-z0-9+#./-]+", cleaned)
    if len(words) < 6 or len(cleaned) < 30:
        return False, "Document contains too little readable text to be evaluated as a resume."

    low = cleaned.lower()

    # Detect accidental Job Description pasted/uploaded into Resume field
    jd_cues = (
        "job title:", "role overview:", "mandatory requirements:", "preferred skills:",
        "experience required:", "qualification required:", "about the role",
        "we are looking for", "minimum qualifications", "apply now",
    )
    jd_hits = sum(1 for cue in jd_cues if cue in low)

    has_contact = bool(
        re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", cleaned)
        or re.search(r"(?:\+?\d[\d\s\-()]{7,}\d)", cleaned)
        or any(k in low for k in ("linkedin.com", "github.com", "curriculum vitae", "resume"))
    )
    has_explicit_headers = bool(
        re.search(
            r"(?:^|\n)\s*(?:skills|technical skills|core competencies|experience|work experience|"
            r"work history|education|academic background|projects|certifications|profile|summary|objective)\s*(?::|\n|$)",
            cleaned,
            re.IGNORECASE,
        )
    )

    if jd_hits >= 2 and not (has_contact or "education:" in low or "technical skills:" in low):
        return (
            False,
            "This text looks like a Job Description rather than a candidate resume. "
            "Place it in the Target Job Description field instead.",
        )

    non_resume_categories: List[Tuple[str, Tuple[str, ...]]] = [
        (
            "invoice or financial statement",
            (
                "tax invoice", "invoice number", "invoice #", "subtotal", "grand total",
                "amount due", "billing address", "payment due", "gstin", "account statement",
                "balance brought forward", "transaction id", "receipt number", "order total",
            ),
        ),
        (
            "assignment, exam, or course document",
            (
                "submission guidelines", "grading rubric", "critical thinking questions",
                "maximum marks", "question 1", "answer any", "answer all questions",
                "due date", "assignment deadline", "course code", "lecture notes", "syllabus",
            ),
        ),
        (
            "legal, travel, or medical document",
            (
                "terms and conditions", "privacy policy", "hereby agrees", "witnesseth",
                "boarding pass", "passenger name", "pnr", "patient name", "prescription", "diagnosis",
            ),
        ),
    ]

    matched_category = ""
    non_resume_hits = 0
    for cat_name, cues in non_resume_categories:
        cat_hits = sum(1 for cue in cues if cue in low)
        if cat_hits > 0:
            non_resume_hits += cat_hits
            if not matched_category:
                matched_category = cat_name

    # Compute structural resume evidence score
    has_profile_terms = bool(
        re.search(
            r"\b(?:experience|work history|employment|skills|education|projects|certifications|"
            r"summary|objective|internship|intern|developer|engineer|scientist|analyst|"
            r"architect|manager|executive|consultant|designer|administrator|coordinator|specialist)\b",
            low,
        )
    )
    edu_rank, _, _ = extract_education(cleaned)
    has_edu_terms = edu_rank >= 0 or bool(
        re.search(r"\b(?:university|college|institute|cgpa|gpa|graduated|schooling|degree)\b", low)
    )
    exp_years = extract_experience_years(cleaned)
    has_exp_or_verbs = (exp_years is not None) or bool(
        re.search(
            r"\b(?:developed|built|designed|implemented|engineered|managed|deployed|created|"
            r"maintained|led|collaborated|worked|analyzed|automated)\b",
            low,
        )
    )
    canonical_skills = extract_skills(cleaned, include_unlisted=False)
    has_skills = len(canonical_skills) >= 2

    resume_signals = sum([
        int(has_profile_terms or has_explicit_headers),
        int(has_contact),
        int(has_edu_terms),
        int(has_exp_or_verbs),
        int(has_skills),
    ])

    strong_resume_identity = has_contact or has_explicit_headers

    if non_resume_hits >= 2 and not strong_resume_identity:
        return (
            False,
            f"Document appears to be a {matched_category} rather than a candidate resume/CV.",
        )
    if non_resume_hits >= 1 and resume_signals <= 1:
        return (
            False,
            f"Document appears to be a {matched_category} with insufficient resume details.",
        )
    if resume_signals < 2:
        return (
            False,
            "No typical resume structure (Skills, Experience, Education, Projects, or role/career indicators) was detected.",
        )

    return True, ""
