# Project Progress Log

## Phase 1: Assignment Inspection & Workspace Setup (Completed)
- Inspected the initial 2-page Technical Specification for the AI/ML Resume-Job Suitability system.
- Verified local Python (`3.13.7`) and Git (`2.53.0`), and installed `pypdf`, `streamlit`, `pytest`, and `nbformat`.
- Created `REQUIREMENT_TRACEABILITY.md`, `TECHNICAL_DECISIONS.md`, `.gitignore`, and `requirements.txt`.

## Phase 2: Dataset Research, Generation & Cleaning (Completed)
- Built `src/data_generation.py` (seed `42`) generating `1,830` raw synthetic pairs across 8 categories, 12 scenarios, aliases, unseen skills, and missing fields.
- Built `src/data_preparation.py` to detect and remove 30 invalid/duplicate rows, yielding `1,800` unique clean pairs (`data/processed/resumes_jobs_clean.csv`) and `data_quality_audit.json`.

## Phase 3: Exploratory Data Analysis (Completed)
- Implemented `src/eda.py` and `notebooks/exploratory_analysis.ipynb`.
- Produced 5 evidence-based findings and saved 5 charts (`assets/charts/eda_01_*.png` to `eda_05_*.png`) in `reports/eda_findings.md`.

## Phase 4: Preprocessing & Leakage-Free Feature Engineering (Completed)
- Built `src/preprocessing.py` with single-pass skill alias normalization, unlisted skill parsing, experience extraction (distinguishing `None` from `0.0`), and qualification parsing.
- Built `PairFeatureExtractor` in `src/feature_engineering.py` combining word/char TF-IDF cosine, 12-component TruncatedSVD (LSA) features, skill coverage, experience/qualification signals, and length calibration.

## Phase 5: Model Training, Comparison & Selection (Completed)
- Executed `python train.py` comparing Dummy Classifier (`0.2087` CV Macro F1), Logistic Regression (`0.7705`), Random Forest (`0.8154`), and Gradient Boosting (`0.8116`).
- Selected Random Forest (`class_weight='balanced'`, `max_depth=14`, `n_estimators=150`) via 5-fold CV Macro F1 and saved `models/suitability_model.joblib`.

## Phase 6: Holdout Evaluation & Error Analysis (Completed)
- Evaluated on locked 360-pair holdout set: `82.78%` Accuracy, `0.8264` Macro F1, `0.8260` Weighted F1.
- Documented category/scenario breakdowns, overfitting check, and 6 detailed error-analysis cases in `reports/evaluation_report.md` and `reports/error_analysis.md`.

## Phase 7: Prediction API & Streamlit Application (Completed)
- Implemented `predict(resume, job_description)` in `predict.py` and scoring/explanation logic in `src/prediction_explanation.py`.
- Built Streamlit UI in `app.py` supporting PDF upload (`pypdf`), plain text input, validation, badges, skill tags, and visualizations.

## Phase 8: Critical Thinking, Automated Testing & GitHub Preparation (Completed)
- Answered all 6 Critical Thinking questions in `reports/critical_thinking.md` and documented assumptions/limitations in `reports/limitations.md`.
- Created `pyproject.toml` and 15 Pytest unit/integration tests across `tests/`; verified `15 passed in 29.78s`.
- Completed `README.md` with setup, commands, metrics, and AI usage disclosure, and initialized local Git repository.
