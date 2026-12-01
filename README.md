# TalentMatch AI — Resume & Job Description Suitability Prediction System

[![Live App](https://img.shields.io/badge/Live%20App-Streamlit%20Cloud-2563eb?style=for-the-badge&logo=streamlit&logoColor=white)](https://talentmatch-resume-job-suitability-app-4ncwkw.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.13-0284c7?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.8.0-f97316?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/Pytest-19%20Passed-10b981?style=for-the-badge&logo=pytest&logoColor=white)](tests/)

**Live Web App:** https://talentmatch-resume-job-suitability-app-4ncwkw.streamlit.app/  
**Author:** Umesh C K ([@umesh512k](https://github.com/umesh512k)) • [umeshck512@gmail.com](mailto:umeshck512@gmail.com)

An end-to-end, offline, reproducible machine learning application that evaluates candidate–job suitability from unstructured resumes (PDF or plain text) and job descriptions. Built as the **TalentMatch AI Resume-Job Suitability Platform**.

---

## Problem Statement & Objectives
Recruiters and hiring platforms need more than brittle keyword matching to evaluate whether a candidate fits a role. This system predicts candidate–job suitability (`Suitable`, `Partially Suitable`, `Unsuitable`) along with a transparent `0–100` Matching Index by combining:
- **Canonical & Unlisted Skill Extraction** (alias normalization such as `ML` -> `Machine Learning`, `JS` -> `JavaScript`, `sklearn` -> `Scikit-learn`, `NLP` -> `Natural Language Processing`)
- **Mandatory vs. Optional Requirement Parsing**
- **Experience & Qualification Compatibility** (explicitly distinguishing **missing information** from **confirmed mismatches**)
- **TF-IDF Lexical, Subword (`char_wb`), and TruncatedSVD (LSA) Semantic Similarity**

All predictions run **100% locally** using a persisted Scikit-learn `Pipeline` (`models/suitability_model.joblib`) with **zero paid APIs** and **zero per-candidate retraining**.

---

## Key Features
- **Callable Python API (`predict.py`):** Exposes `predict(resume, job_description)` returning a strictly JSON-serializable dictionary with `matching_score`, `suitability`, `matched_skills`, `missing_mandatory_requirements`, `experience_assessment`, `qualification_assessment`, and `prediction_explanation`.
- **Streamlit Web Application (`app.py`):** Includes **Candidate Evaluator**, **Batch Shortlist Ranking** (multi-PDF or `---`-separated resumes), and **Skill Guide & Session Insights** with PDF extraction (`pypdf`), non-resume document detection, Light/Dark modes, mobile optimization, and alignment breakdown charts.
- **Leakage-Free ML Pipeline (`src/feature_engineering.py`, `src/model_training.py`):** `PairFeatureExtractor`, `TruncatedSVD`, and `StandardScaler` fit strictly inside each 5-fold Stratified CV training split.
- **Automated Verification (`tests/`):** Pytest suite covering dataset schema, preprocessing, feature shapes, model loading, `predict()` edge cases, PDF extraction, and headless Streamlit startup.

---

## Technology Stack
- **Language:** Python 3.13
- **Data & Numerics:** Pandas, NumPy, SciPy
- **ML & NLP:** Scikit-learn (`TfidfVectorizer`, `TruncatedSVD`, `DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`), Joblib
- **Visualization:** Matplotlib, Seaborn
- **UI & PDF:** Streamlit, PyPDF
- **Testing:** Pytest

---

## Architecture & Project Structure
```text
TalentMatch_AI/
|-- app.py                          # Streamlit web application
|-- predict.py                      # Standalone predict(resume, job_description) API
|-- train.py                        # Reproducible end-to-end training & evaluation runner
|-- requirements.txt                # Pinned minimum dependencies
|-- .gitignore
|-- PROJECT_PROGRESS.md
|-- TECHNICAL_DECISIONS.md
|-- REQUIREMENT_TRACEABILITY.md
|
|-- data/
|   |-- raw/                        # Raw generated dataset (1,830 pairs with audit issues)
|   |-- processed/                  # Cleaned dataset (1,800 pairs) + quality audit JSON
|
|-- src/
|   |-- __init__.py
|   |-- data_generation.py          # Synthetic multi-scenario dataset generator (seed=42)
|   |-- data_preparation.py         # Data quality audit, cleaning, and deduplication
|   |-- eda.py                      # Statistical analysis & 5 chart exports
|   |-- preprocessing.py            # Text cleaning, skill alias normalization, exp/edu parsing
|   |-- feature_engineering.py      # Leakage-free PairFeatureExtractor (TF-IDF + LSA + signals)
|   |-- model_training.py           # 5-fold Stratified CV, tuning, and model selection
|   |-- model_evaluation.py         # Holdout evaluation, confusion matrix, error analysis
|   |-- prediction_explanation.py   # Matching Index calculation & missing-vs-mismatch logic
|
|-- models/
|   |-- suitability_model.joblib    # Persisted winning Scikit-learn Pipeline
|   |-- model_metadata.json         # Training metadata & CV results
|
|-- notebooks/
|   |-- exploratory_analysis.ipynb  # Interactive EDA notebook
|
|-- reports/
|   |-- dataset_methodology.md
|   |-- eda_findings.md
|   |-- model_comparison.md
|   |-- evaluation_report.md
|   |-- error_analysis.md
|   |-- critical_thinking.md
|   |-- limitations.md
|   |-- evaluation_summary.json
|
|-- experiments/
|   |-- experiment_log.md
|
|-- assets/charts/                  # EDA & evaluation PNG visualizations
|-- tests/                          # Pytest automated test suite
```

---

## Dataset Sources & Preparation Methodology
No pre-labeled training dataset is bundled externally. Public resume datasets (such as Kaggle category-only resume datasets) lack paired job descriptions, mandatory vs. optional requirements, and missing-vs-mismatch labels. Therefore, we built a reproducible synthetic dataset generator (`src/data_generation.py`, `seed=42`) producing **1,830 raw pairs** and **1,800 cleaned unique pairs** across 8 technical job categories plus unseen hybrid job titles and emerging skills (`Polars`, `DuckDB`, `LangGraph`, `Rust`). **All labels are synthetic and are not real employer decisions.**

`src/data_preparation.py` audits and cleans the raw data:
- Normalized 15 inconsistent label strings
- Removed 6 empty resumes and 6 invalid negative experience records
- Deduplicated 18 exact duplicates / 24 duplicate text pairs
- Preserved `NaN` metadata in 140 missing-experience and 214 missing-education rows for missing-vs-mismatch testing

See [reports/dataset_methodology.md](reports/dataset_methodology.md) for full details.

---

## EDA Highlights (5 Evidence-Based Findings)
1. **Mandatory Skill Coverage Drives Separation (`r = 0.746`):** Mean mandatory skill coverage is `0.846` for `Suitable`, `0.624` for `Partially Suitable`, and `0.214` for `Unsuitable`, yet class IQR overlap prevents rule-only classification.
2. **Experience Deficits Downgrade Skilled Candidates:** Among candidates with `>=75%` mandatory skills (`n = 767`), `74.05%` are `Suitable` overall, dropping to `14.95%` when experience lags by `>1` year (`n = 107`).
3. **Missing Info Is Distinct From Mismatch:** Profiles omitting experience (`75.0% Suitable`, `25.0% Partially Suitable`) or education (`75.7% Suitable`, `19.16% Partially Suitable`) are never automatically marked `Unsuitable`.
4. **Resume Length Is Weakly Correlated (`r = 0.1237`):** Verbose filler does not equal suitability; L2-normalized TF-IDF and `len_ratio` prevent length bias.
5. **Adjacent Role Transfers Cause Overlap (`n = 149`):** Shared ecosystem tools (`Python`, `SQL`, `Git`, `Docker`) result in `57.72% Partially Suitable` and `38.93% Unsuitable`, motivating bigram TF-IDF and LSA context features.

Full charts and stats: [reports/eda_findings.md](reports/eda_findings.md).

---

## Model Comparison & Holdout Evaluation
Models were tuned via **5-fold Stratified Cross-Validation** on the 80% training split (`n = 1,440`) and evaluated once on the locked 20% holdout test set (`n = 360`). Selection used **CV Macro F1** (never accuracy alone).

| Model | Tuned Hyperparameters | 5-Fold CV Macro F1 | Holdout Accuracy | Holdout Macro F1 | Holdout Weighted F1 |
|---|---|---:|---:|---:|---:|
| Dummy Classifier (Baseline) | `{'strategy': 'most_frequent'}` | 0.2087 | 0.4556 | 0.2087 | 0.2852 |
| Logistic Regression | `{'C': 0.25, 'class_weight': None}` | 0.7705 | 0.7861 | 0.7868 | 0.7850 |
| **Random Forest (Selected)** | `{'class_weight': None, 'max_depth': 12, 'min_samples_leaf': 2, 'n_estimators': 250}` | **0.8118** | **0.8194** | **0.8181** | **0.8177** |
| Gradient Boosting | `{'learning_rate': 0.1, 'max_depth': 3, 'n_estimators': 200}` | 0.8116 | 0.8194 | 0.8255 | 0.8190 |

Holdout per-class F1 (`Random Forest`): `Unsuitable = 0.85`, `Partially Suitable = 0.74`, `Suitable = 0.87`. Detailed analysis and 6 error/challenging test cases are documented in [reports/evaluation_report.md](reports/evaluation_report.md) and [reports/error_analysis.md](reports/error_analysis.md).

---

## Setup & Usage

### 1. Environment Setup
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train Model & Regenerate Reports
```bash
python train.py
```

### 4. Run Web Application
```bash
streamlit run app.py
```

### 5. Run Automated Tests
```bash
pytest
```

### 6. Use the Python Prediction Function Directly
```python
from predict import predict

result = predict(
    resume="Priya Sharma | 3 years experience | B.Tech CS | Skills: Python, SQL, ML, Scikit-learn, Docker",
    job_description="Hiring ML Engineer. Mandatory: Python, Machine Learning, Scikit-learn, Docker. 2+ years."
)
print(result)
```

---

## Matching Score Meaning
The `matching_score` (`0–100`) is a **Matching Index** derived from the trained Random Forest's predicted class probabilities:
$$\text{Raw Index} = 100 \times \big(0.52 \cdot P(\text{Partially Suitable}) + 1.0 \cdot P(\text{Suitable})\big)$$
bounded within class consistency bands (`Suitable: 70–100`, `Partially Suitable: 40–69`, `Unsuitable: 0–39`) so the numeric score and classification label always remain logically consistent.

---

## Assumptions, Limitations & Critical Thinking
- Assumptions & limitations: [reports/limitations.md](reports/limitations.md)
- Answers to all 6 Critical Thinking & Reliability questions: [reports/critical_thinking.md](reports/critical_thinking.md)

---

## AI Usage Disclosure
An AI coding assistant (Antigravity / Gemini) was used to accelerate modular code scaffolding, documentation drafting, and test creation. Every dataset generation rule, preprocessing regex, cross-validation pipeline, evaluation chart, and automated test was independently executed and verified locally on Python 3.13, with all reported numbers taken directly from actual command outputs.
