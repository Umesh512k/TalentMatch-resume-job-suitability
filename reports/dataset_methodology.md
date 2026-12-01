# Dataset Research and Preparation Methodology

## 1. Independent Research & Source Assessment
No pre-labeled training dataset is provided externally for this problem. Before constructing a dataset, we evaluated standard public alternatives:
- **Public resume text classification datasets (e.g., Kaggle Resume Dataset):** Typically contain single-column resumes mapped to broad job category strings (`Data Science`, `Java Developer`), **without** paired job descriptions, mandatory vs. optional skill distinctions, or three-tier suitability ground-truth labels (`Suitable`, `Partially Suitable`, `Unsuitable`).
- **Public job-matching benchmarks:** Often rely on proprietary platform logs, lack explicit missing-vs-mismatch scenarios, or have restrictive non-reproducible scraping origins.

**Decision & Disclosure:** We built a reproducible, transparent **synthetic dataset generator** (`src/data_generation.py`, fixed seed `42`) specifically designed for multi-factor Resume–Job Description suitability evaluation. **All labels in this dataset are synthetic and must not be claimed as real employer hiring decisions.**

## 2. Dataset Schema & Size
- **Raw dataset (`data/raw/resumes_jobs_raw.csv`):** 1,830 rows, 14 columns (includes intentionally injected duplicates, empty resumes, invalid negative experience values, and inconsistent label strings to validate cleaning).
- **Cleaned dataset (`data/processed/resumes_jobs_clean.csv`):** 1,800 unique `(resume_text, job_description)` pairs across 8 core technical job categories (`Python Developer`, `Java Developer`, `Data Scientist`, `Data Analyst`, `Web Developer`, `Machine Learning Engineer`, `Software Engineer`, `DevOps / Cloud Engineer`) plus unseen hybrid job titles and emerging skills.

Columns:
- `pair_id`, `job_category`, `job_title`, `scenario_tag`
- `resume_text`, `job_description` (the **only** inputs seen by the ML feature extractor during training and inference)
- Ground-truth audit metadata (never passed as model features): `candidate_skills`, `required_skills`, `mandatory_skills`, `candidate_experience_years`, `required_experience_years`, `candidate_education`, `required_education`, `suitability_label`

## 3. Difficult Scenarios Included
To test generalization and avoid fragile template matching, the generator explicitly varies formatting (structured, narrative, short, poorly formatted, long with extracurricular filler) and covers:
1. Strong technical skills with insufficient experience (`strong_skills_low_exp`)
2. Good experience but missing mandatory skills (`good_exp_missing_mandatory`)
3. Missing qualification information (`missing_edu`)
4. Missing experience information (`missing_exp`)
5. Unfamiliar/emerging skills such as `Polars`, `DuckDB`, `LangGraph`, `Mojo`, `Rust`, `Airflow`, `dbt` (`unfamiliar_skills`)
6. Unseen/hybrid job titles (`unseen_job_title`)
7. Skill alias variations (`ML`/`Machine Learning`, `JS`/`JavaScript`, `sklearn`/`Scikit-learn`, `NLP`/`Natural Language Processing`, `Postgres`/`SQL`, `k8s`/`Kubernetes`)
8. Adjacent role transfers sharing common ecosystem tools (`adjacent_role_transfer`)
9. Unrelated domain applicants (`unrelated`)

## 4. Ground-Truth Label Methodology & Assumptions
Labels (`Suitable`, `Partially Suitable`, `Unsuitable`) are derived from a multi-factor latent score combining:
- Mandatory skill coverage (weight `0.42`) and optional skill coverage (`0.16`)
- Role alignment (`+0.14` vs `-0.05`)
- Experience gap (`cand_exp - req_exp`) with explicit neutral/uncertainty treatment when experience is missing (`None`) rather than treating missing as `0` years
- Qualification compatibility and field relevance
- Gaussian rater noise (`sigma = 0.045`) to reflect realistic borderline ambiguity

## 5. Data Quality Issues Identified & Addressed (`src/data_preparation.py`)
The preparation script audits and logs issues into `data/processed/data_quality_audit.json`:
- Normalized 15 inconsistent label strings (`"suitable "`, `"partially suitable "`, etc.)
- Removed 6 rows with empty resume text and 6 rows with invalid negative experience (`-5.0`)
- Deduplicated exact and text-identical `(resume_text, job_description)` pairs (removed 18 duplicate rows) so no identical pair can leak across train/test splits
- Preserved `NaN` values in `candidate_experience_years` (140 rows) and `candidate_education` (214 rows) as legitimate missing-profile scenarios

## 6. Biases & Limitations
- **Synthetic generation bias:** Even with multiple formatting styles and noise, synthetic text has lower lexical diversity than real-world multi-page CVs scraped across industries.
- **English-only tech domain:** Vocabulary and degree patterns focus on English-language technical and data roles.
- **Class imbalance:** Clean data contains `Suitable` (820), `Partially Suitable` (630), and `Unsuitable` (350), requiring Macro F1 evaluation and balanced weighting experiments rather than relying on accuracy alone.
