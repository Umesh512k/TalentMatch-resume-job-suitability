# Exploratory Data Analysis (EDA) Findings

## Dataset Overview & Quality Audit
- **Raw dataset:** 1830 rows x 14 columns
- **Data quality issues detected and cleaned (`src/data_preparation.py`):**
  - Exact duplicate rows: 18
  - Duplicate `(resume_text, job_description)` pairs: 24
  - Empty resume texts: 6
  - Invalid negative experience rows: 6
  - Inconsistent label casing/whitespace: 15
  - Total invalid/duplicate rows removed: 30
- **Clean processed dataset:** 1800 unique pairs across 8 job categories
- **Class distribution:** Suitable = 820, Partially Suitable = 630, Unsuitable = 350
- **Intentional missing profile metadata (preserved for missing-vs-mismatch handling):**
  - Missing candidate experience: 140 rows (7.8%)
  - Missing candidate education: 214 rows (11.9%)

![Class and Category Distribution](../assets/charts/eda_01_class_and_category_distribution.png)

---

## Five Evidence-Based Findings

### Finding 1: Mandatory Skill Coverage Strongly Separates Suitability Tiers, Yet Leaves Overlap
- **Research Question:** How strongly does extracted mandatory skill coverage correlate with candidate suitability?
- **Analysis Method:** Extracted normalized mandatory skills from raw text via `src/preprocessing.py`, computed Pearson correlation against ordinal suitability (`Unsuitable=0, Partially Suitable=1, Suitable=2`), and compared class-level means and medians.
- **Statistical Result:** Pearson correlation r = 0.746. Mean mandatory skill coverage: Suitable = 0.846 (median 1.000), Partially Suitable = 0.624 (median 0.667), Unsuitable = 0.214 (median 0.250).
- **Visualization:** ![Mandatory Skill Coverage](../assets/charts/eda_02_mandatory_skill_coverage.png)
- **Interpretation:** Mandatory skill coverage is the single strongest signal, but overlapping interquartile ranges between `Suitable` and `Partially Suitable` prove that skill matching alone cannot classify candidates accurately.
- **Relevance to Project:** Justifies combining mandatory skill coverage with experience, qualification, and contextual TF-IDF features rather than building a pure skill-counting rule.

### Finding 2: Strong Technical Skills Do Not Guarantee Suitability When Experience Falls Short
- **Research Question:** How frequently are candidates with >=75% mandatory skills downgraded due to insufficient experience?
- **Analysis Method:** Filtered pairs with `mandatory_skill_coverage >= 0.75` and stated experience (n = 767), then isolated cases with `experience_gap < -1.0` years (n = 107).
- **Statistical Result:** Overall, 74.05% of high-skill candidates are Suitable, but when experience lags by more than 1 year, the Suitable rate drops to 14.95%.
- **Visualization:** ![Experience Gap High Skill](../assets/charts/eda_03_experience_gap_high_skill.png)
- **Interpretation:** Seniority gaps convert otherwise skill-qualified candidates into `Partially Suitable` or `Unsuitable`.
- **Relevance to Project:** Confirms the need for explicit `exp_diff` and `exp_meets_req` features in the ML pipeline.

### Finding 3: Missing Profile Information Must Be Distinguished From Confirmed Mismatches
- **Research Question:** How do resumes omitting experience or education behave compared to profiles with confirmed mismatches?
- **Analysis Method:** Grouped records by missingness flags (`exp_missing_flag`, `edu_missing_flag`) and calculated `Suitable` vs `Partially Suitable` rates.
- **Statistical Result:** When experience is missing, `Partially Suitable` is 25.0% and `Suitable` is 75.0%; when education is missing, `Partially Suitable` is 19.16% and `Suitable` is 75.7%.
- **Visualization:** ![Skills and Missing Info](../assets/charts/eda_04_skills_and_missing_info.png)
- **Interpretation:** Omitting experience or education introduces uncertainty (usually shifting predictions toward `Partially Suitable` or requiring human review) rather than proving zero capability.
- **Relevance to Project:** Directly drives our design of `cand_exp_known` and `cand_edu_known` indicator features and separate explanation text for missing vs mismatched fields.

### Finding 4: Resume Length Alone Is a Misleading Proxy for Suitability
- **Research Question:** Does longer resume text correlate with higher candidate suitability?
- **Analysis Method:** Measured character length across all 1800 resumes and computed correlation with ordinal suitability, inspecting long-resume filler scenarios vs short compact resumes.
- **Statistical Result:** Pearson correlation between resume length and suitability is r = 0.1237 (near zero / weak).
- **Visualization:** ![Resume Length and Scenarios](../assets/charts/eda_05_length_and_scenarios.png)
- **Interpretation:** Long resumes containing extracurricular filler or unrelated history can still be `Unsuitable`, while concise short resumes with exact skills can be `Suitable` or `Partially Suitable`. Naive bag-of-words counts without normalization would be misled by verbosity.
- **Relevance to Project:** Motivates L2-normalized TF-IDF cosine similarity and `resume_len_log` / `len_ratio` length-calibration features.

### Finding 5: Adjacent Role Transfers Create High Ambiguity Despite Shared Tools
- **Research Question:** How do candidates transferring from adjacent technical roles (e.g., Data Scientist applying to Python Backend or DevOps) distribute across classes?
- **Analysis Method:** Analyzed the `adjacent_role_transfer` scenario subgroup (n = 149).
- **Statistical Result:** Adjacent-role applicants distribute as: {'Partially Suitable': 57.72, 'Unsuitable': 38.93, 'Suitable': 3.36}.
- **Visualization:** See right panel of ![Scenario Mix](../assets/charts/eda_05_length_and_scenarios.png).
- **Interpretation:** Shared ecosystem tools (Python, Git, SQL, Docker) inflate basic keyword overlap, yet role-specific context separates true matches from partial transfers.
- **Relevance to Project:** Justifies adding bigram TF-IDF and TruncatedSVD (LSA) interaction features to capture broader role context beyond isolated keywords.
