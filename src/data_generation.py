"""Reproducible synthetic dataset generator for Resume-Job Suitability Prediction.

Clearly disclosed as synthetic data because no labeled external training dataset is bundled with the project.
Generates realistic, varied (resume_text, job_description) pairs across multiple job
categories, difficulty scenarios, skill aliases, missing information, and noisy text.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

RANDOM_SEED = 42

# Canonical skill -> list of surface aliases used when generating text
SKILL_ALIASES: Dict[str, List[str]] = {
    "Python": ["Python", "Python 3", "python"],
    "Java": ["Java", "Core Java", "Java 17", "JDK"],
    "JavaScript": ["JavaScript", "JS", "ES6+", "Javascript"],
    "TypeScript": ["TypeScript", "TS"],
    "SQL": ["SQL", "PostgreSQL", "Postgres", "MySQL", "T-SQL"],
    "Pandas": ["Pandas", "pandas"],
    "NumPy": ["NumPy", "Numpy", "numpy"],
    "Scikit-learn": ["Scikit-learn", "sklearn", "scikit learn", "Scikit Learn"],
    "Machine Learning": ["Machine Learning", "ML", "statistical learning"],
    "Deep Learning": ["Deep Learning", "DL", "Neural Networks"],
    "Natural Language Processing": ["Natural Language Processing", "NLP", "text mining"],
    "TensorFlow": ["TensorFlow", "TF", "Tensorflow"],
    "PyTorch": ["PyTorch", "Torch"],
    "XGBoost": ["XGBoost", "xgboost"],
    "Statistics": ["Statistics", "Statistical Analysis", "Probability & Statistics"],
    "Data Visualization": ["Data Visualization", "Matplotlib", "Seaborn", "Plotly"],
    "Power BI": ["Power BI", "PowerBI"],
    "Tableau": ["Tableau", "Tableau Desktop"],
    "Excel": ["Excel", "Microsoft Excel", "Advanced Excel"],
    "Django": ["Django", "Django REST Framework", "DRF"],
    "Flask": ["Flask", "Python Flask"],
    "FastAPI": ["FastAPI", "Fast API"],
    "Spring Boot": ["Spring Boot", "Spring", "Spring MVC"],
    "Hibernate": ["Hibernate", "JPA"],
    "React": ["React", "React.js", "ReactJS"],
    "Node.js": ["Node.js", "NodeJS", "Express.js"],
    "HTML/CSS": ["HTML/CSS", "HTML5 & CSS3", "HTML, CSS"],
    "Git": ["Git", "GitHub", "GitLab"],
    "Docker": ["Docker", "containers", "Docker Compose"],
    "Kubernetes": ["Kubernetes", "k8s"],
    "AWS": ["AWS", "Amazon Web Services", "EC2/S3"],
    "REST APIs": ["REST APIs", "RESTful APIs", "API development"],
    "Microservices": ["Microservices", "microservice architecture"],
    "CI/CD": ["CI/CD", "GitHub Actions", "Jenkins"],
    "Linux": ["Linux", "Ubuntu", "Unix shell"],
    "Data Structures & Algorithms": ["Data Structures & Algorithms", "DSA", "Algorithms"],
    "System Design": ["System Design", "distributed systems"],
    "MLOps": ["MLOps", "MLflow", "model deployment"],
    "Spark": ["Apache Spark", "PySpark", "Spark"],
}

# Unfamiliar/emerging skills injected to test generalization to unseen vocabulary
UNSEEN_SKILLS: List[str] = [
    "Polars", "DuckDB", "LangGraph", "Mojo", "HTMX", "Vite", "Grafana",
    "Superset", "Trino", "Rust", "Go", "dbt", "Snowflake", "Airflow",
    "Ray", "vLLM", "Qdrant", "Pydantic", "Bun", "Astro",
]

JOB_PROFILES: Dict[str, Dict] = {
    "Python Developer": {
        "titles": ["Python Developer", "Backend Python Engineer", "Python Software Developer"],
        "unseen_titles": ["API Automation Specialist", "Python Platform Developer"],
        "mandatory": ["Python", "SQL", "REST APIs", "Git"],
        "optional": ["Django", "Flask", "FastAPI", "Docker", "Linux", "AWS", "PyTorch"],
        "adjacent": ["JavaScript", "CI/CD", "Data Structures & Algorithms"],
        "preferred_edu": ["Bachelors", "Masters"],
        "summary_phrases": [
            "Build scalable backend services and clean REST endpoints.",
            "Develop server-side Python applications, database queries, and automated tests.",
            "Maintain API microservices, optimize SQL queries, and collaborate with product teams.",
        ],
    },
    "Java Developer": {
        "titles": ["Java Developer", "Java Backend Engineer", "Senior Java Developer"],
        "unseen_titles": ["Enterprise JVM Engineer", "Core Services Java Specialist"],
        "mandatory": ["Java", "Spring Boot", "SQL", "REST APIs"],
        "optional": ["Hibernate", "Microservices", "Docker", "Git", "CI/CD", "Kubernetes"],
        "adjacent": ["Linux", "System Design", "AWS"],
        "preferred_edu": ["Bachelors", "Masters"],
        "summary_phrases": [
            "Design enterprise Java applications using Spring Boot and relational databases.",
            "Develop high-throughput backend microservices in Java with clean OOP design.",
            "Implement RESTful web services, ORM mappings, and CI/CD pipelines.",
        ],
    },
    "Data Scientist": {
        "titles": ["Data Scientist", "Applied Data Scientist", "Junior Data Scientist"],
        "unseen_titles": ["Decision Science Analyst", "Quantitative ML Specialist"],
        "mandatory": ["Python", "Pandas", "Scikit-learn", "Machine Learning", "Statistics"],
        "optional": ["SQL", "NumPy", "Data Visualization", "XGBoost", "Natural Language Processing", "Deep Learning"],
        "adjacent": ["TensorFlow", "PyTorch", "Spark", "AWS"],
        "preferred_edu": ["Bachelors", "Masters", "PhD"],
        "summary_phrases": [
            "Develop predictive models, run statistical experiments, and communicate business insights.",
            "Clean messy datasets, engineer features, and validate supervised ML models.",
            "Partner with stakeholders to translate business questions into data science solutions.",
        ],
    },
    "Data Analyst": {
        "titles": ["Data Analyst", "Business Data Analyst", "BI & Data Analyst"],
        "unseen_titles": ["Product Insights Analyst", "Revenue Analytics Specialist"],
        "mandatory": ["SQL", "Excel", "Data Visualization", "Statistics"],
        "optional": ["Python", "Pandas", "Power BI", "Tableau"],
        "adjacent": ["NumPy", "Git"],
        "preferred_edu": ["Bachelors", "Masters"],
        "summary_phrases": [
            "Analyze operational KPIs, build executive dashboards, and write complex SQL queries.",
            "Turn raw transactional tables into actionable reports and trend analyses.",
            "Maintain BI reporting suites and perform ad-hoc statistical data audits.",
        ],
    },
    "Web Developer": {
        "titles": ["Web Developer", "Full-Stack Web Developer", "Frontend Web Engineer"],
        "unseen_titles": ["Interactive UI Developer", "Web Experience Engineer"],
        "mandatory": ["HTML/CSS", "JavaScript", "React", "Git"],
        "optional": ["TypeScript", "Node.js", "REST APIs", "SQL", "Docker"],
        "adjacent": ["Python", "FastAPI", "AWS"],
        "preferred_edu": ["Bachelors", "Diploma", "Masters"],
        "summary_phrases": [
            "Build responsive web interfaces and integrate frontend components with REST APIs.",
            "Deliver modern, accessible browser applications with clean JavaScript and CSS.",
            "Collaborate with designers to ship fast, cross-browser web experiences.",
        ],
    },
    "Machine Learning Engineer": {
        "titles": ["Machine Learning Engineer", "ML Engineer", "Applied AI/ML Engineer"],
        "unseen_titles": ["Production AI Systems Engineer", "NLP Platform Engineer"],
        "mandatory": ["Python", "Machine Learning", "Scikit-learn", "Docker"],
        "optional": ["PyTorch", "TensorFlow", "Deep Learning", "Natural Language Processing", "MLOps", "FastAPI", "AWS"],
        "adjacent": ["SQL", "Git", "Kubernetes", "Spark"],
        "preferred_edu": ["Bachelors", "Masters", "PhD"],
        "summary_phrases": [
            "Productionize ML pipelines, optimize inference latency, and deploy models with Docker.",
            "Train, evaluate, and serve NLP and tabular ML models in scalable environments.",
            "Bridge research prototypes and reliable production machine learning services.",
        ],
    },
    "Software Engineer": {
        "titles": ["Software Engineer", "SDE-1", "Backend Software Engineer"],
        "unseen_titles": ["Platform Product Engineer", "Core Systems Developer"],
        "mandatory": ["Data Structures & Algorithms", "Git", "SQL", "REST APIs"],
        "optional": ["Python", "Java", "System Design", "Docker", "Linux", "CI/CD", "AWS"],
        "adjacent": ["JavaScript", "TypeScript", "Microservices"],
        "preferred_edu": ["Bachelors", "Masters"],
        "summary_phrases": [
            "Write maintainable, well-tested software modules and participate in code reviews.",
            "Architect reliable backend components with strong algorithmic and database fundamentals.",
            "Contribute across the SDLC from technical design to automated testing and deployment.",
        ],
    },
    "DevOps / Cloud Engineer": {
        "titles": ["DevOps Engineer", "Cloud Infrastructure Engineer", "Site Reliability Engineer"],
        "unseen_titles": ["Platform Automation Engineer", "Release Reliability Specialist"],
        "mandatory": ["Linux", "Docker", "CI/CD", "AWS"],
        "optional": ["Kubernetes", "Python", "Git", "Microservices"],
        "adjacent": ["SQL", "REST APIs", "System Design"],
        "preferred_edu": ["Bachelors", "Diploma", "Masters"],
        "summary_phrases": [
            "Automate cloud infrastructure, container orchestration, and CI/CD release workflows.",
            "Ensure high availability, observability, and secure deployments across cloud environments.",
            "Manage Kubernetes clusters, Linux servers, and Infrastructure-as-Code pipelines.",
        ],
    },
}

EDU_LEVELS = ["Diploma", "Bachelors", "Masters", "PhD"]
EDU_RANK = {"Unknown": -1, "Diploma": 1, "Bachelors": 2, "Masters": 3, "PhD": 4}
EDU_TEXT_VARIANTS = {
    "Diploma": [
        "Diploma in Computer Applications",
        "Polytechnic Diploma in Information Technology",
        "Post-Secondary Diploma in Software Systems",
    ],
    "Bachelors": [
        "B.Tech in Computer Science and Engineering",
        "B.E. in Information Technology",
        "B.Sc. in Computer Science",
        "Bachelor of Engineering in Software Engineering",
        "B.Sc. in Mathematics and Computing",
    ],
    "Masters": [
        "M.Tech in Artificial Intelligence",
        "M.Sc. in Data Science",
        "MCA (Master of Computer Applications)",
        "Master of Science in Computer Science",
    ],
    "PhD": [
        "Ph.D. in Machine Learning",
        "Doctorate in Computer Science",
    ],
}

UNRELATED_EDU = [
    "B.A. in History",
    "Bachelor of Commerce (B.Com)",
    "B.A. in English Literature",
    "Bachelor of Fine Arts",
]

FIRST_NAMES = [
    "Aarav", "Priya", "Rohan", "Ananya", "Vikram", "Sneha", "Karthik", "Meera",
    "Arjun", "Divya", "Siddharth", "Neha", "Rahul", "Pooja", "Aditya", "Kavya",
    "Nikhil", "Shreya", "Ishaan", "Tanvi", "Varun", "Riya", "Manish", "Nandini",
]
LAST_NAMES = [
    "Sharma", "Patel", "Verma", "Iyer", "Nair", "Gupta", "Reddy", "Kulkarni",
    "Singh", "Mehta", "Das", "Joshi", "Rao", "Bansal", "Chopra", "Desai",
]


def _pick_alias(rng: random.Random, skill: str) -> str:
    aliases = SKILL_ALIASES.get(skill, [skill])
    return rng.choice(aliases)


def _format_experience_phrase(rng: random.Random, years: float) -> str:
    if years < 0.5:
        return rng.choice([
            "Fresher / 0 years of industry experience (academic projects only)",
            "Entry-level graduate with internship exposure",
            "0.3 years internship experience",
        ])
    y_str = f"{int(years)}" if years == int(years) else f"{years:.1f}"
    return rng.choice([
        f"{y_str} years of experience",
        f"{y_str}+ yrs professional experience",
        f"Total work experience: {y_str} years",
        f"Over {y_str} years working in software/data teams",
    ])


def _format_resume_text(
    rng: random.Random,
    name: str,
    target_role_hint: str,
    skills: List[str],
    exp_years: float | None,
    edu_str: str | None,
    style: str,
    extra_noise: bool = False,
) -> str:
    skill_tokens = [_pick_alias(rng, s) for s in skills]
    rng.shuffle(skill_tokens)
    skills_joined = ", ".join(skill_tokens)

    exp_line = _format_experience_phrase(rng, exp_years) if exp_years is not None else ""
    edu_line = edu_str if edu_str is not None else ""

    project_bits = [
        f"Built end-to-end solution utilizing {skill_tokens[0]}." if skill_tokens else "Completed academic capstone project.",
        f"Collaborated in agile sprints and improved workflow reliability using {skill_tokens[min(1, len(skill_tokens)-1)]}." if skill_tokens else "",
        "Documented technical workflows and presented outcomes to stakeholders.",
    ]

    if style == "structured":
        lines = [f"Candidate: {name}", f"Headline: {target_role_hint}"]
        if exp_line:
            lines.append(f"Experience: {exp_line}")
        if edu_line:
            lines.append(f"Education: {edu_line}")
        lines.append(f"Technical Skills: {skills_joined}")
        lines.append("Projects & Work History:")
        lines.extend(f"- {b}" for b in project_bits if b)
        text = "\n".join(lines)
    elif style == "narrative":
        parts = [f"{name} is a motivated {target_role_hint}."]
        if exp_line:
            parts.append(f"Background includes {exp_line}.")
        parts.append(f"Core technical stack covers {skills_joined}.")
        if edu_line:
            parts.append(f"Academic qualification: {edu_line}.")
        parts.append(" ".join(b for b in project_bits if b))
        text = " ".join(parts)
    elif style == "short":
        parts = [f"{name} | {target_role_hint}", f"Skills: {skills_joined}"]
        if exp_line:
            parts.append(exp_line)
        if edu_line:
            parts.append(edu_line)
        text = " | ".join(parts)
    elif style == "poorly_formatted":
        # Simulate messy PDF extraction: irregular spacing, lowercase, bullets mixed
        raw = f"{name.lower()} --- {target_role_hint}   "
        if exp_line:
            raw += f"exp:: {exp_line.lower()}  "
        raw += f"skills: {' / '.join(skill_tokens)}  "
        if edu_line:
            raw += f"edu - {edu_line}  "
        raw += "projects: " + " ; ".join(b for b in project_bits if b)
        text = raw
    else:  # long resume with unrelated filler
        filler = (
            "Extracurriculars & Volunteer Work: Organized college cultural fest, "
            "participated in marathon, mentored photography club, managed event logistics "
            "and budget spreadsheets for university symposium. Awards: Best Team Spirit 2023. "
            "Hobbies: Chess, trekking, reading science fiction, community tutoring."
        )
        lines = [
            f"CURRICULUM VITAE - {name}",
            f"Target Profile: {target_role_hint}",
        ]
        if exp_line:
            lines.append(f"Work Experience Summary: {exp_line}")
        if edu_line:
            lines.append(f"Education & Certifications: {edu_line}")
        lines.append(f"Skills Inventory: {skills_joined}")
        lines.append("Detailed Experience:")
        lines.extend(f"* {b}" for b in project_bits if b)
        lines.append(filler)
        text = "\n".join(lines)

    if extra_noise:
        text = text.replace(",", " , ").replace("  ", " ").strip()
    return text


def _format_job_description(
    rng: random.Random,
    title: str,
    summary: str,
    mandatory: List[str],
    optional: List[str],
    req_exp: float,
    req_edu: str,
) -> str:
    mand_str = ", ".join(_pick_alias(rng, s) for s in mandatory)
    opt_str = ", ".join(_pick_alias(rng, s) for s in optional) if optional else "None specified"
    exp_int = int(round(req_exp))
    exp_phrase = (
        "0-1 years (freshers welcome)"
        if exp_int == 0
        else rng.choice([
            f"{exp_int}+ years of relevant experience",
            f"Minimum {exp_int} years experience required",
            f"At least {exp_int} years in a similar role",
        ])
    )
    edu_phrase = {
        "Diploma": "Diploma or Bachelor's degree in a technical field",
        "Bachelors": "Bachelor's degree in Computer Science, Engineering, or related field",
        "Masters": "Master's degree (or equivalent research/industry experience) in CS/Data Science",
        "PhD": "PhD or Master's with strong research publications",
    }[req_edu]

    template_style = rng.choice(["structured", "paragraph"])
    if template_style == "structured":
        return (
            f"Job Title: {title}\n"
            f"Role Overview: {summary}\n"
            f"Mandatory Requirements: {mand_str}\n"
            f"Good to Have / Preferred Skills: {opt_str}\n"
            f"Experience Required: {exp_phrase}\n"
            f"Qualification Required: {edu_phrase}"
        )
    return (
        f"We are hiring a {title}. {summary} "
        f"Must-have skills include {mand_str}. "
        f"Nice to have skills: {opt_str}. "
        f"Candidates should have {exp_phrase} and a {edu_phrase}."
    )


def _compute_suitability_label(
    rng: random.Random,
    cand_skills: set,
    mandatory: List[str],
    optional: List[str],
    cand_exp: float | None,
    req_exp: float,
    cand_edu_rank: int,
    req_edu_rank: int,
    role_match: bool,
    edu_relevant: bool,
    scenario: str,
) -> str:
    """Multi-factor latent suitability score + realistic boundary ambiguity.

    Intentionally avoids any single-feature deterministic rule so that ML models
    must combine skill coverage, mandatory coverage, experience, education, and text context.
    """
    mand_cov = len(cand_skills & set(mandatory)) / max(1, len(mandatory))
    opt_cov = len(cand_skills & set(optional)) / max(1, len(optional))

    # Latent score in [0, 1]
    score = 0.42 * mand_cov + 0.16 * opt_cov
    score += 0.14 if role_match else -0.05

    if cand_exp is None:
        # Missing info is NOT treated as 0 years; slight uncertainty penalty
        score += 0.08
    else:
        gap = cand_exp - req_exp
        if gap >= 0:
            score += 0.18
        elif gap >= -1.0:
            score += 0.09
        elif gap >= -2.5:
            score -= 0.04
        else:
            score -= 0.15

    if cand_edu_rank == -1:
        score += 0.06  # unstated education -> neutral/slight uncertainty
    else:
        if cand_edu_rank >= req_edu_rank and edu_relevant:
            score += 0.12
        elif cand_edu_rank >= req_edu_rank and not edu_relevant:
            score += 0.03
        elif cand_edu_rank == req_edu_rank - 1:
            score += 0.05
        else:
            score -= 0.08

    # Inject small realistic human-rater noise (sigma=0.045)
    score += rng.gauss(0.0, 0.045)

    # Hard realistic domain constraints combined smoothly with latent score
    if scenario == "unrelated":
        return "Unsuitable"
    if mand_cov < 0.25 and not role_match:
        return "Unsuitable"
    if mand_cov >= 0.75 and (cand_exp is None or cand_exp >= req_exp - 0.5) and score >= 0.66:
        return "Suitable"
    if score >= 0.72 and mand_cov >= 0.70:
        return "Suitable"
    if score >= 0.42 and mand_cov >= 0.33:
        return "Partially Suitable"
    if mand_cov >= 0.70 and cand_exp is not None and cand_exp < req_exp - 1.5:
        return "Partially Suitable"
    return "Unsuitable"


def generate_raw_dataset(
    output_path: str | Path = "data/raw/resumes_jobs_raw.csv",
    n_base_samples: int = 1800,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate raw synthetic dataset including intentional realistic quality issues."""
    rng = random.Random(seed)
    np.random.seed(seed)

    categories = list(JOB_PROFILES.keys())
    scenarios = [
        "balanced_match",
        "balanced_match",
        "strong_skills_low_exp",
        "good_exp_missing_mandatory",
        "missing_edu",
        "missing_exp",
        "unfamiliar_skills",
        "unseen_job_title",
        "poorly_formatted",
        "short_resume",
        "long_resume",
        "adjacent_role_transfer",
        "unrelated",
    ]

    records = []
    for idx in range(n_base_samples):
        job_cat = categories[idx % len(categories)]
        profile = JOB_PROFILES[job_cat]
        scenario = rng.choice(scenarios)

        mandatory = list(profile["mandatory"])
        # Vary subset slightly so JDs are not identical
        if len(mandatory) > 3 and rng.random() < 0.35:
            mandatory = rng.sample(mandatory, k=len(mandatory) - 1) + [rng.choice(profile["optional"])]
        optional = rng.sample(profile["optional"], k=min(len(profile["optional"]), rng.randint(2, 4)))

        req_exp = float(rng.choice([0, 1, 2, 3, 4, 5]))
        req_edu = rng.choice(profile["preferred_edu"])
        req_edu_rank = EDU_RANK[req_edu]

        use_unseen_title = scenario == "unseen_job_title" or rng.random() < 0.12
        job_title = rng.choice(profile["unseen_titles"] if use_unseen_title else profile["titles"])
        summary = rng.choice(profile["summary_phrases"])

        if scenario == "unfamiliar_skills":
            extra_unseen = rng.sample(UNSEEN_SKILLS, k=2)
            optional = optional + [extra_unseen[0]]

        jd_text = _format_job_description(rng, job_title, summary, mandatory, optional, req_exp, req_edu)

        # Build candidate profile according to scenario
        name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        role_match = True
        edu_relevant = True
        style = rng.choice(["structured", "narrative"])
        cand_exp: float | None = max(0.0, round(req_exp + rng.uniform(-1.0, 3.0), 1))
        cand_edu_choice = rng.choice(EDU_LEVELS)
        cand_edu_str: str | None = rng.choice(EDU_TEXT_VARIANTS[cand_edu_choice])
        cand_edu_rank = EDU_RANK[cand_edu_choice]
        target_role_hint = job_title

        if scenario == "balanced_match":
            tier = rng.choice(["strong", "mid", "weak"])
            if tier == "strong":
                cand_skills = set(mandatory) | set(rng.sample(optional, k=max(1, len(optional) - 1)))
                cand_exp = round(req_exp + rng.uniform(0.0, 3.5), 1)
                cand_edu_choice = req_edu if req_edu in EDU_LEVELS else "Bachelors"
                cand_edu_str = rng.choice(EDU_TEXT_VARIANTS[cand_edu_choice])
                cand_edu_rank = EDU_RANK[cand_edu_choice]
            elif tier == "mid":
                k_m = max(1, len(mandatory) - rng.randint(1, 2))
                cand_skills = set(rng.sample(mandatory, k=k_m)) | set(rng.sample(optional, k=1))
                cand_exp = max(0.0, round(req_exp + rng.uniform(-1.5, 1.5), 1))
            else:
                cand_skills = set(rng.sample(mandatory, k=1)) | set(rng.sample(profile["adjacent"], k=1))
                cand_exp = max(0.0, round(req_exp - rng.uniform(1.0, 3.0), 1))
        elif scenario == "strong_skills_low_exp":
            req_exp = float(rng.choice([3, 4, 5]))
            jd_text = _format_job_description(rng, job_title, summary, mandatory, optional, req_exp, req_edu)
            cand_skills = set(mandatory) | set(rng.sample(optional, k=min(2, len(optional))))
            cand_exp = round(rng.uniform(0.0, 1.0), 1)
        elif scenario == "good_exp_missing_mandatory":
            k_m = max(1, len(mandatory) // 2)
            cand_skills = set(rng.sample(mandatory, k=k_m)) | set(optional) | set(profile["adjacent"])
            cand_exp = round(req_exp + rng.uniform(1.5, 5.0), 1)
        elif scenario == "missing_edu":
            cand_skills = set(rng.sample(mandatory, k=max(2, len(mandatory) - rng.randint(0, 1)))) | set(rng.sample(optional, k=1))
            cand_edu_str = None
            cand_edu_rank = -1
        elif scenario == "missing_exp":
            cand_skills = set(rng.sample(mandatory, k=max(2, len(mandatory) - rng.randint(0, 1)))) | set(rng.sample(optional, k=1))
            cand_exp = None
        elif scenario == "unfamiliar_skills":
            cand_skills = set(rng.sample(mandatory, k=max(2, len(mandatory) - 1))) | set(rng.sample(UNSEEN_SKILLS, k=3))
        elif scenario == "unseen_job_title":
            cand_skills = set(rng.sample(mandatory, k=max(2, len(mandatory) - rng.randint(0, 1)))) | set(rng.sample(optional, k=2))
            target_role_hint = rng.choice(profile["unseen_titles"])
        elif scenario == "poorly_formatted":
            style = "poorly_formatted"
            cand_skills = set(rng.sample(mandatory, k=rng.randint(1, len(mandatory)))) | set(rng.sample(optional, k=1))
        elif scenario == "short_resume":
            style = "short"
            cand_skills = set(rng.sample(mandatory, k=rng.randint(1, len(mandatory))))
            if rng.random() < 0.5:
                cand_edu_str = None
                cand_edu_rank = -1
        elif scenario == "long_resume":
            style = "long"
            cand_skills = set(rng.sample(mandatory, k=rng.randint(2, len(mandatory)))) | set(rng.sample(optional, k=2))
        elif scenario == "adjacent_role_transfer":
            other_cat = rng.choice([c for c in categories if c != job_cat])
            other_prof = JOB_PROFILES[other_cat]
            role_match = False
            target_role_hint = rng.choice(other_prof["titles"])
            cand_skills = set(rng.sample(other_prof["mandatory"], k=min(3, len(other_prof["mandatory"])))) | set(
                rng.sample(mandatory, k=min(2, len(mandatory)))
            )
        else:  # unrelated
            other_cats = [c for c in categories if c != job_cat]
            other_prof = JOB_PROFILES[rng.choice(other_cats)]
            role_match = False
            edu_relevant = False
            target_role_hint = rng.choice(["Sales Executive", "Operations Coordinator", "HR Generalist", "Content Writer"])
            cand_skills = set(rng.sample(other_prof["optional"], k=min(2, len(other_prof["optional"])))) - set(mandatory)
            if not cand_skills:
                cand_skills = {"Communication", "MS Word"}
            cand_edu_str = rng.choice(UNRELATED_EDU)
            cand_edu_rank = 2

        resume_text = _format_resume_text(
            rng=rng,
            name=name,
            target_role_hint=target_role_hint,
            skills=sorted(cand_skills),
            exp_years=cand_exp,
            edu_str=cand_edu_str,
            style=style,
            extra_noise=(scenario == "poorly_formatted"),
        )

        label = _compute_suitability_label(
            rng=rng,
            cand_skills=cand_skills,
            mandatory=mandatory,
            optional=optional,
            cand_exp=cand_exp,
            req_exp=req_exp,
            cand_edu_rank=cand_edu_rank,
            req_edu_rank=req_edu_rank,
            role_match=role_match,
            edu_relevant=edu_relevant,
            scenario=scenario,
        )

        records.append({
            "pair_id": f"PAIR_{idx + 1:04d}",
            "job_category": job_cat,
            "job_title": job_title,
            "scenario_tag": scenario,
            "resume_text": resume_text,
            "job_description": jd_text,
            "candidate_skills": "|".join(sorted(cand_skills)),
            "required_skills": "|".join(sorted(set(mandatory) | set(optional))),
            "mandatory_skills": "|".join(mandatory),
            "candidate_experience_years": cand_exp if cand_exp is not None else np.nan,
            "required_experience_years": req_exp,
            "candidate_education": cand_edu_str if cand_edu_str is not None else np.nan,
            "required_education": req_edu,
            "suitability_label": label,
        })

    df = pd.DataFrame(records)

    # Intentionally inject realistic raw data quality issues for data_preparation.py to detect & fix:
    # 1) 18 exact duplicate rows
    dup_rows = df.sample(n=18, random_state=seed).copy()
    # 2) 12 corrupted rows (empty text or impossible negative experience)
    corrupt_rows = df.sample(n=12, random_state=seed + 1).copy()
    corrupt_rows.iloc[:6, corrupt_rows.columns.get_loc("resume_text")] = ""
    corrupt_rows.iloc[6:, corrupt_rows.columns.get_loc("candidate_experience_years")] = -5.0
    # 3) Inconsistent label formatting in 15 rows
    df_dirty = pd.concat([df, dup_rows, corrupt_rows], ignore_index=True)
    dirty_idx = df_dirty.sample(n=15, random_state=seed + 2).index
    df_dirty.loc[dirty_idx, "suitability_label"] = df_dirty.loc[dirty_idx, "suitability_label"].str.lower() + " "

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df_dirty.to_csv(out, index=False)
    return df_dirty


if __name__ == "__main__":
    generated = generate_raw_dataset()
    print(f"Generated raw dataset shape: {generated.shape}")
    print(generated["suitability_label"].value_counts(dropna=False))
