# Error Analysis & Challenging Cases

Total holdout test predictions: 360 | Correct: 295 | Incorrect: 65

Below are detailed analyses of concrete misclassified / low-confidence boundary cases observed on the holdout test set:

### Case 1: `PAIR_0454` — Applied AI/ML Engineer (`adjacent_role_transfer`)
- **Candidate & Job Characteristics:** Mandatory skill coverage = 0.5, Candidate exp = 2.9 yrs (extracted: 2.9), Required exp = 1.0 yrs, TF-IDF cosine = 0.039, Missing mandatory = ['Python', 'Scikit-learn']
- **Expected Prediction:** `Partially Suitable`
- **Actual Prediction:** `Unsuitable` (confidence: 0.472)
- **Why the Model Failed / Struggled:** Shared ecosystem tools (Python/SQL/Git/Docker) raised lexical similarity despite a different target domain.
- **Root Cause:** LSA and keyword overlap treat shared tools similarly to core domain requirements.
- **Recommended Measurable Improvement:** Weight role-title/domain context alignment higher using domain-specific n-grams or sentence embeddings.

### Case 2: `PAIR_1343` — Backend Software Engineer (`short_resume`)
- **Candidate & Job Characteristics:** Mandatory skill coverage = 0.75, Candidate exp = 1.9 yrs (extracted: 1.9), Required exp = 1.0 yrs, TF-IDF cosine = 0.133, Missing mandatory = ['Git']
- **Expected Prediction:** `Partially Suitable`
- **Actual Prediction:** `Suitable` (confidence: 0.553)
- **Why the Model Failed / Struggled:** Missing profile fields created ambiguity near the boundary between Suitable and Partially Suitable.
- **Root Cause:** Absence of explicit seniority/degree cues leaves uncertainty that overlaps with borderline rater noise.
- **Recommended Measurable Improvement:** Add probabilistic confidence intervals and prompt recruiters for unverified fields when uncertainty is high.

### Case 3: `PAIR_1103` — SDE-1 (`missing_exp`)
- **Candidate & Job Characteristics:** Mandatory skill coverage = 1.0, Candidate exp = None yrs (extracted: None), Required exp = 4.0 yrs, TF-IDF cosine = 0.151, Missing mandatory = []
- **Expected Prediction:** `Suitable`
- **Actual Prediction:** `Partially Suitable` (confidence: 0.5)
- **Why the Model Failed / Struggled:** Missing profile fields created ambiguity near the boundary between Suitable and Partially Suitable.
- **Root Cause:** Absence of explicit seniority/degree cues leaves uncertainty that overlaps with borderline rater noise.
- **Recommended Measurable Improvement:** Add probabilistic confidence intervals and prompt recruiters for unverified fields when uncertainty is high.

### Case 4: `PAIR_1100` — Data Analyst (`good_exp_missing_mandatory`)
- **Candidate & Job Characteristics:** Mandatory skill coverage = 0.667, Candidate exp = 1.8 yrs (extracted: 1.8), Required exp = 0.0 yrs, TF-IDF cosine = 0.084, Missing mandatory = ['Data Visualization']
- **Expected Prediction:** `Partially Suitable`
- **Actual Prediction:** `Suitable` (confidence: 0.654)
- **Why the Model Failed / Struggled:** Borderline multi-factor score near the decision threshold between adjacent suitability classes.
- **Root Cause:** Realistic boundary overlap (rater noise) when mandatory coverage and experience pull in opposite directions.
- **Recommended Measurable Improvement:** Use ordinal classification loss or calibrated probability thresholds tuned on validation macro-F1.

### Case 5: `PAIR_0462` — Applied AI/ML Engineer (`poorly_formatted`)
- **Candidate & Job Characteristics:** Mandatory skill coverage = 1.0, Candidate exp = 0.0 yrs (extracted: 0.0), Required exp = 0.0 yrs, TF-IDF cosine = 0.178, Missing mandatory = []
- **Expected Prediction:** `Partially Suitable`
- **Actual Prediction:** `Suitable` (confidence: 0.579)
- **Why the Model Failed / Struggled:** Borderline multi-factor score near the decision threshold between adjacent suitability classes.
- **Root Cause:** Realistic boundary overlap (rater noise) when mandatory coverage and experience pull in opposite directions.
- **Recommended Measurable Improvement:** Use ordinal classification loss or calibrated probability thresholds tuned on validation macro-F1.

### Case 6: `PAIR_0693` — Interactive UI Developer (`unseen_job_title`)
- **Candidate & Job Characteristics:** Mandatory skill coverage = 0.667, Candidate exp = 6.0 yrs (extracted: 6.0), Required exp = 4.0 yrs, TF-IDF cosine = 0.044, Missing mandatory = ['HTML/CSS']
- **Expected Prediction:** `Suitable`
- **Actual Prediction:** `Partially Suitable` (confidence: 0.512)
- **Why the Model Failed / Struggled:** Borderline multi-factor score near the decision threshold between adjacent suitability classes.
- **Root Cause:** Realistic boundary overlap (rater noise) when mandatory coverage and experience pull in opposite directions.
- **Recommended Measurable Improvement:** Use ordinal classification loss or calibrated probability thresholds tuned on validation macro-F1.
