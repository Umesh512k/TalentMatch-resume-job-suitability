# Technical Decisions Log

## 1. Local Offline ML Architecture (No Paid APIs)
- **Decision:** Use Python, Scikit-learn, TF-IDF (`TfidfVectorizer`), TruncatedSVD (LSA), and structured NLP feature extraction rather than external LLM APIs.
- **Reason:** Assignment Section 6 prohibits requiring paid APIs, and Section 2D requires genuine supervised ML rather than relying on external LLM responses or purely hand-written rules. Local `joblib`-serialized models ensure fast, deterministic, offline inference during CampusPe's independent evaluation.

## 2. Dataset Strategy: Transparent Synthetic Dataset Generation
- **Decision:** Build a reproducible, multi-scenario synthetic dataset (`src/data_generation.py`, seed `42`) with realistic noise, missing fields, skill aliases, and multi-factor probabilistic ground-truth rules rather than fabricating real employer labels.
- **Reason:** CampusPe does not provide training data, and public resume datasets rarely contain paired `(resume, job_description, suitability_label, mandatory_skills)` annotations with explicit missing-vs-mismatch scenarios. All labels are explicitly disclosed as synthetic.

## 3. Leakage-Free Scikit-learn Pipeline Design (`src/feature_engineering.py`)
- **Decision:** Implement `PairFeatureExtractor` as a custom Scikit-learn `BaseEstimator, TransformerMixin` wrapped inside `Pipeline([("features", ...), ("scaler", StandardScaler()), ("clf", ...)])`.
- **Reason:** Fitting `TfidfVectorizer` (word n-grams + char n-grams), `TruncatedSVD`, and `StandardScaler` exclusively inside each cross-validation fold prevents vocabulary, IDF, and scaling leakage from validation/test sets.

## 4. Separating Missing Information From Confirmed Mismatches (`src/preprocessing.py`, `src/prediction_explanation.py`)
- **Decision:** Never impute unstated experience or unstated education as `0` without a separate missingness flag (`cand_exp_known`, `cand_edu_known`). Unknown fields receive neutral `exp_meets_req = 0.5` / `edu_diff = 0.0`, and explanations explicitly report `"Missing information ... not a confirmed mismatch"`.
- **Reason:** Assignment Section 3 explicitly requires distinguishing missing resume details from confirmed mismatches.

## 5. Matching Score (0-100) Formula & Consistency (`src/prediction_explanation.py`)
- **Decision:** Compute the Matching Index as `100 * (0.52 * P(Partially Suitable) + 1.0 * P(Suitable))` from the trained classifier's predicted probabilities, bounded within class consistency bands (`Suitable: 70-100`, `Partially Suitable: 40-69`, `Unsuitable: 0-39`).
- **Reason:** Anchors the 0-100 score directly to the ML model's uncertainty rather than arbitrary hard-coded heuristics, while guaranteeing the score and suitability label never contradict each other. We treat it as a **Matching Index** rather than a calibrated probability unless post-hoc calibration is applied.

## 6. Model Selection Criterion (`src/model_training.py`)
- **Decision:** Select the winning model using **5-fold Stratified CV Macro F1** (never accuracy alone, and never the holdout test set), while checking the Train-to-CV Macro F1 gap to guard against overfitting.
- **Reason:** Because `Unsuitable` represents ~19.4% of pairs, accuracy alone favors majority classes, whereas Macro F1 weights all three suitability tiers equally.
