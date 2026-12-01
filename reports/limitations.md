# Project Limitations & Assumptions

## Key Assumptions
1. **Input Language & Structure:** Resumes and job descriptions are primarily English-language text (plain text or selectable-text PDFs; scanned image PDFs require external OCR).
2. **Mandatory vs. Optional Skill Cues:** When a job description explicitly separates mandatory/must-have sections from preferred/nice-to-have sections, those headings are respected. For free-form job descriptions without headings, detected technical skills are conservatively treated as mandatory requirements.
3. **Missing Information Policy:** Omitted experience or education in a resume is treated as **unverified missing information** rather than a confirmed failure (`0` years or no degree).
4. **Matching Score Interpretation:** The `0–100` score is a **Matching Index** derived from the model's predicted class probabilities (`100 * (0.52 * P(Partially Suitable) + 1.0 * P(Suitable))`, bounded by class consistency bands) rather than a post-hoc calibrated real-world probability of hiring.

## Known Limitations
1. **Synthetic Dataset Origin:** Training and test metrics (`81.94%` accuracy, `0.8181` Macro F1 on 360 holdout pairs) come from our reproducible synthetic dataset and must not be claimed as real-world ATS performance.
2. **Closed Skill Synonym Dictionary:** Although `src/preprocessing.py` extracts unlisted explicit skills and `char_wb` TF-IDF captures subword similarity, semantic equivalence between unrelated surface names (e.g., `Polars` vs `Pandas`, `GCP` vs `AWS`) is limited without dense pretrained embeddings (`unfamiliar_skills` test accuracy: `72.73%`).
3. **Adjacent Role Ambiguity:** Candidates transferring across tech roles share common tools (`Python`, `SQL`, `Git`, `Docker`), making `adjacent_role_transfer` the hardest evaluation slice (`51.43%` test accuracy).
4. **Model Variance:** `RandomForestClassifier(max_depth=12, min_samples_leaf=2)` exhibits `0.9909` training Macro F1 vs `0.8118` CV Macro F1, indicating room for stronger leaf-size regularization and probability calibration.
5. **PDF Extraction Scope:** `pypdf` extracts embedded text streams only; image-only/scanned PDFs return a helpful warning asking the user to paste text rather than running OCR.
