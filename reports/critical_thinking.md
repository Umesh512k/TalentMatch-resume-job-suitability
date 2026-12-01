# Critical Thinking & Model Reliability Analysis

All answers below connect software engineering and machine learning principles directly to our implemented pipeline (`src/preprocessing.py`, `src/feature_engineering.py`, `src/model_training.py`, `src/model_evaluation.py`) and observed experimental evidence.

---

## Question 1: How would you verify whether a model reporting 98% accuracy is reliable?

**Technical Reasoning:** High overall accuracy on an imbalanced or leaked dataset is frequently misleading. For instance, in recruitment screening, if 80% of applicants are `Unsuitable`, a trivial model predicting only `Unsuitable` scores 80% accuracy while having zero recall on `Suitable` candidates. Even 98% accuracy can hide **data leakage**, **duplicate train/test pairs**, **target-encoding leakage**, or **single-feature shortcuts**.

**Verification Steps Applied in This Project:**
1. **Compare Against a Trivial Baseline:** In `src/model_training.py`, we first ran `DummyClassifier(strategy="most_frequent")`, which scored `0.4556` accuracy (`0.2087` Macro F1) on the holdout set. Any real model must substantially outperform both accuracy and Macro F1 baselines.
2. **Inspect Per-Class & Macro Metrics:** Accuracy hides minority-class collapse. We report **Macro F1 (`0.8181`)**, **Weighted F1 (`0.8177`)**, **Confusion Matrix**, and per-class F1 (`Unsuitable: 0.85`, `Partially Suitable: 0.74`, `Suitable: 0.87`) in `reports/evaluation_report.md`.
3. **Audit Data Leakage & Deduplication:** In `src/data_preparation.py`, we removed 18 exact duplicates and 24 duplicate `(resume_text, job_description)` pairs before splitting, and placed `TfidfVectorizer`, `TruncatedSVD`, and `StandardScaler` inside fold-isolated CV transforms (`src/model_training.py`) so no test vocabulary or IDF weights leak into training.
4. **Slice & Stress-Test Subgroup Generalization:** A 98% aggregate score can mask catastrophic failure on hard slices. Evaluating by scenario in `reports/evaluation_report.md` revealed that while `unrelated` scored `100%`, `adjacent_role_transfer` dropped to `51.43%` and `unfamiliar_skills` dropped to `72.73%`.
5. **Check Train-vs-CV Variance & Probability Calibration:** We explicitly track `CV Train Macro F1` (`0.9909` for Random Forest with `min_samples_leaf=2, max_depth=12`) vs `CV Validation Macro F1` (`0.8118`), exposing overfitting that an accuracy-only summary would conceal.

---

## Question 2: How would you identify the root cause of incorrect predictions?

**Technical Reasoning:** Root-cause analysis separates **data/labeling errors**, **preprocessing extraction failures**, **missing-feature blindness**, and **model boundary/capacity limitations**.

**Systematic Diagnostic Workflow Implemented in `src/model_evaluation.py` & `reports/error_analysis.md`:**
1. **Stratify Errors by Scenario and Job Category:** In `reports/evaluation_report.md`, slicing test accuracy by `scenario_tag` immediately pinpointed our two weakest regimes: `adjacent_role_transfer` (`51.43%`) and `unfamiliar_skills` (`72.73%`), and by category identified `Java Developer` (`0.7703` Macro F1) as slightly weaker than `DevOps / Cloud Engineer` (`0.8926`).
2. **Compare Raw Ground Truth vs Extracted Signals:** For every misclassified case in `reports/error_analysis.md` (e.g., `PAIR_0545`, `PAIR_0355`, `PAIR_1343`), we print both true metadata and what `src/preprocessing.py` actually extracted (`extracted_mand_cov`, `extracted_cand_exp`, `tfidf_word_cosine`). This verifies whether an error came from a regex extraction miss (preprocessing bug) vs the classifier's decision boundary (modeling error).
3. **Inspect Feature Importances & Class Probabilities:** Checking confidence (`0.529` on `PAIR_0545`, `0.555` on `PAIR_1343`) shows that many errors cluster near low-confidence class boundaries (`0.50–0.65`) where mandatory skill overlap and domain mismatch conflict.
4. **Practical Fix Loop:** Once categorized, extraction misses are fixed in `src/preprocessing.py` (with regression tests in `tests/test_preprocessing.py`), while boundary errors guide new interaction features or ordinal loss functions.

---

## Question 3: How would you improve performance without collecting additional data?

**Technical Reasoning:** When sample count (`n = 1,440` training pairs) is fixed, performance gains come from better **signal representation**, **regularization**, **calibration**, and **error-driven feature engineering**:

1. **Richer Domain-Specific Feature Interactions:** Our error analysis on `adjacent_role_transfer` (`57.14%`) and `strong_skills_low_exp` (`85.19%`) shows that linear/tree splits benefit from explicit interaction terms such as `mandatory_skill_coverage * exp_meets_req` and separate **title-to-title TF-IDF similarity** (distinguishing the candidate's target headline from shared tool keywords like `Git`, `SQL`, `Docker`).
2. **Pretrained Local Semantic Embeddings (Zero-Shot):** Replacing or augmenting `TruncatedSVD` with frozen local embeddings (e.g., open-source `sentence-transformers` or character-subword embeddings) captures semantic proximity between unseen tools like `Polars` and `Pandas` without needing extra labeled rows.
3. **Tune Decision Thresholds & Ordinal Structure:** Suitability is ordered (`Unsuitable < Partially Suitable < Suitable`). Using ordinal classification (two binary classifiers: `>= Partially Suitable` and `== Suitable`) or tuning class probability thresholds on CV Macro F1 directly improves `Partially Suitable` F1 (`0.74`, currently our lowest class F1).
4. **Control Overfitting in Tree Ensembles:** Unregularized `max_depth=14` Random Forest hit `1.0000` Train Macro F1 vs `0.8154` CV Macro F1 (`0.1846` gap); adding `min_samples_leaf=2, max_depth=12` lowered Train Macro F1 to `0.9909` (`0.1790` gap vs `0.8118` CV). Further tightening `min_samples_leaf` (`4–6`) or applying `CalibratedClassifierCV` reduces variance without any additional data.

---

## Question 4: How would your solution handle unseen skills, job roles and candidate profiles?

**Technical Reasoning:** A production hiring system fails if it depends on a closed dictionary of known job titles or skills.

**Mechanisms Built Into Our Implementation:**
1. **Subword Character N-Gram TF-IDF (`char_wb`, 3–5 chars):** Inside `PairFeatureExtractor` (`src/feature_engineering.py`), `tfidf_char_cosine` captures morphological and partial string overlap even for completely unseen technologies, hyphenations, or noisy PDF text (`poorly_formatted` achieved `92.31%` holdout accuracy).
2. **Dynamic Unlisted Skill Extraction (`src/preprocessing.py`):** `_extract_unlisted_tokens_from_skill_lines` captures unfamiliar tools listed in resume/JD skill sections (such as `Polars`, `DuckDB`, `LangGraph`, `Rust`) so they still participate in `matched_skills`, `missing_mandatory_requirements`, and `skill_coverage`.
3. **Title-Agnostic Requirement Parsing:** `extract_jd_requirements` never hardcodes a lookup table of job titles; it dynamically parses mandatory skills, optional skills, experience, and degree requirements directly from the JD text. On our holdout test set, `unseen_job_title` achieved **`90.0%` accuracy** (27/30) without any title-specific rules.
4. **Safe Handling of Missing & Short Profiles:** Missing experience (`None`) or missing education (`-1`) is encoded with explicit indicator flags (`cand_exp_known`, `cand_edu_known`) rather than imputed as `0`, and `predict()` validates empty/short inputs safely without crashing (`tests/test_prediction.py`).

*Honest Limitation:* When an unseen skill has zero lexical similarity to its equivalent in the JD (e.g., `Polars` vs `Pandas`), `unfamiliar_skills` accuracy dropped to `72.73%`, showing where semantic embeddings would help.

---

## Question 5: How would you monitor model performance and detect degradation after deployment?

**Technical Reasoning:** Without true hiring feedback loops (which arrive weeks later), post-deployment monitoring must combine **input/feature drift**, **prediction drift**, **confidence tracking**, and **delayed human-in-the-loop labels**.

**Practical Monitoring Plan:**
1. **Input & Feature Distribution Drift:** Log the distributions of key extracted features (`mandatory_skill_coverage`, `tfidf_word_cosine`, `cand_exp_known` rate, `resume_len_log`) in production and compare against training baselines using **Population Stability Index (PSI)** or **Kolmogorov–Smirnov (KS)** tests. A spike in `missing_mandatory_count` or drop in `tfidf_word_cosine` signals new terminology (e.g., new AI frameworks) or broken PDF extraction.
2. **Prediction & Confidence Shift:** Track weekly class proportions (`Suitable / Partially Suitable / Unsuitable`) and the percentage of low-confidence predictions (`max(P) < 0.55`). Sudden surges in `Partially Suitable` or low-confidence predictions warn of domain shift.
3. **Human Recruiter Override Rate (Proxy Label):** Whenever recruiters shortlist a candidate the model scored `Unsuitable` or reject a `Suitable` candidate, log the override and periodically compute rolling **Macro F1** and **confusion matrices** by job category.
4. **Automated Canary & Regression Suite:** Before deploying updated models or synonym dictionaries, run `pytest` edge-case checks (`tests/test_prediction.py`) plus a golden validation slice to ensure no silent regression on missing-vs-mismatch behavior.

---

## Question 6: What are the three most significant limitations of your implementation, and how would you address them?

1. **Synthetic Training Data & Domain Scope**
   - *Limitation:* Because no pre-labeled external employer dataset is bundled with the project, the model was trained on `1,800` synthetic English-language technical resume–JD pairs (`src/data_generation.py`). Real-world resumes have far messier multi-column layouts, varied phrasing, non-tech roles, and implicit project descriptions.
   - *How to Address:* Collect anonymized real recruiter-labeled `(resume, JD, shortlist_decision)` pairs, apply active learning on low-confidence predictions (`max_prob < 0.60`), and fine-tune or evaluate on real-world out-of-domain benchmarks before production use.

2. **Lexical Skill Matching Misses Deep Semantic Equivalence (`unfamiliar_skills` = 72.73%, `adjacent_role_transfer` = 51.43%)**
   - *Limitation:* Our skill extractor uses a finite alias dictionary (`SKILL_SYNONYMS`) plus word/char TF-IDF and 12-component LSA. It cannot infer that `Polars` or `PySpark` fulfills a `Pandas` requirement unless explicitly listed, and shared tools (`Python`, `SQL`, `Git`) inflate scores across adjacent roles (`PAIR_0545`).
   - *How to Address:* Integrate local pretrained sentence/transformer embeddings (e.g., `all-MiniLM-L6-v2` running offline via `sentence-transformers`) to compute semantic cosine similarity between role responsibilities and skill descriptions, plus a section-weighted title alignment feature.

3. **Tree Overfitting & Uncalibrated Matching Index (`Train F1 = 0.9909` vs `CV F1 = 0.8118`)**
   - *Limitation:* Even with `min_samples_leaf=2` and `max_depth=12`, the selected `RandomForestClassifier` exhibits a `0.1790` train-to-CV gap, and raw Random Forest vote proportions are not strictly calibrated probabilities—meaning the 0–100 Matching Score must be treated as a **Matching Index** rather than a true probability of hiring success.
   - *How to Address:* Tune regularization (`min_samples_leaf`, shallower `max_depth`), apply `CalibratedClassifierCV(method="isotonic" / "sigmoid")` on out-of-fold validation predictions, and verify calibration using Brier score and reliability curves.
