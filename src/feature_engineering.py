"""Leakage-free feature engineering pipeline for Resume-Job pairs.

Transforms raw (resume_text, job_description) pairs into a combined numerical feature
matrix containing:
1. TF-IDF lexical & character n-gram similarity (fit strictly on training data)
2. Latent Semantic Analysis (TruncatedSVD) topic alignment features
3. Structured skill coverage & mandatory/optional requirement ratios
4. Experience compatibility & explicit missing-information indicators
5. Qualification compatibility & field relevance features
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.preprocessing import (
    extract_jd_requirements,
    extract_resume_profile,
    normalize_for_matching,
)

LSA_COMPONENTS = 12

BASE_FEATURE_NAMES: List[str] = [
    "tfidf_word_cosine",
    "tfidf_char_cosine",
    "lsa_cosine_sim",
    "jaccard_token_overlap",
    "skill_coverage",
    "mandatory_skill_coverage",
    "optional_skill_coverage",
    "matched_skill_count",
    "missing_mandatory_count",
    "extra_candidate_skill_count",
    "cand_exp_known",
    "req_exp_known",
    "cand_exp_years",
    "req_exp_years",
    "exp_diff",
    "exp_meets_req",
    "cand_edu_known",
    "req_edu_known",
    "cand_edu_rank",
    "req_edu_rank",
    "edu_diff",
    "edu_tech_relevant",
    "resume_len_log",
    "jd_len_log",
    "len_ratio",
] + [f"lsa_interact_{i}" for i in range(LSA_COMPONENTS)]


def _safe_cosine(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def _rowwise_sparse_cosine(mat_a, mat_b) -> np.ndarray:
    a_norm = normalize(mat_a, norm="l2", copy=True)
    b_norm = normalize(mat_b, norm="l2", copy=True)
    dots = a_norm.multiply(b_norm).sum(axis=1)
    return np.asarray(dots).ravel().astype(float)


def _extract_pair_inputs(X: Any) -> Tuple[List[str], List[str]]:
    if isinstance(X, pd.DataFrame):
        resumes = X["resume_text"].fillna("").astype(str).tolist()
        jds = X["job_description"].fillna("").astype(str).tolist()
        return resumes, jds
    resumes, jds = [], []
    for row in X:
        resumes.append(str(row[0] or ""))
        jds.append(str(row[1] or ""))
    return resumes, jds


def compute_structured_pair_signals(resume_text: str, jd_text: str) -> Dict[str, Any]:
    """Compute interpretable structured signals used both as ML features and explanations."""
    res_prof = extract_resume_profile(resume_text)
    jd_reqs = extract_jd_requirements(jd_text)

    cand_skills = res_prof["skills"]
    mand_skills = jd_reqs["mandatory_skills"]
    opt_skills = jd_reqs["optional_skills"]
    all_jd_skills = jd_reqs["all_skills"]

    cand_map = {s.lower(): s for s in cand_skills}
    mand_map = {s.lower(): s for s in mand_skills}
    opt_map = {s.lower(): s for s in opt_skills}
    all_jd_map = {s.lower(): s for s in all_jd_skills}

    matched_all = [all_jd_map[k] for k in all_jd_map if k in cand_map]
    matched_mand = [mand_map[k] for k in mand_map if k in cand_map]
    missing_mand = [mand_map[k] for k in mand_map if k not in cand_map]
    matched_opt = [opt_map[k] for k in opt_map if k in cand_map]
    missing_opt = [opt_map[k] for k in opt_map if k not in cand_map]
    extra_cand = [cand_map[k] for k in cand_map if k not in all_jd_map]

    skill_cov = len(matched_all) / max(1, len(all_jd_skills))
    mand_cov = len(matched_mand) / max(1, len(mand_skills))
    opt_cov = len(matched_opt) / max(1, len(opt_skills)) if opt_skills else skill_cov

    cand_exp = res_prof["experience_years"]
    req_exp = jd_reqs["required_experience_years"]
    cand_exp_known = 1.0 if cand_exp is not None else 0.0
    req_exp_known = 1.0 if req_exp is not None else 0.0

    cand_exp_val = float(cand_exp) if cand_exp is not None else 0.0
    req_exp_val = float(req_exp) if req_exp is not None else 0.0

    if cand_exp is not None and req_exp is not None:
        exp_diff = float(cand_exp - req_exp)
        exp_meets = 1.0 if cand_exp >= req_exp else (0.5 if cand_exp >= req_exp - 0.5 else 0.0)
    else:
        exp_diff = 0.0
        exp_meets = 0.5  # Unknown -> neutral/uncertain, NOT confirmed mismatch

    cand_edu_rank = res_prof["education_rank"]
    req_edu_rank = jd_reqs["required_education_rank"]
    cand_edu_known = 1.0 if cand_edu_rank >= 0 else 0.0
    req_edu_known = 1.0 if req_edu_rank >= 0 else 0.0

    if cand_edu_rank >= 0 and req_edu_rank >= 0:
        edu_diff = float(cand_edu_rank - req_edu_rank)
    else:
        edu_diff = 0.0

    tech_rel = res_prof["education_tech_relevant"]
    edu_tech_flag = 1.0 if tech_rel is True else (0.0 if tech_rel is False else 0.5)

    res_norm = normalize_for_matching(resume_text)
    jd_norm = normalize_for_matching(jd_text)
    res_tokens = set(res_norm.split())
    jd_tokens = set(jd_norm.split())
    union_len = len(res_tokens | jd_tokens)
    jaccard = len(res_tokens & jd_tokens) / union_len if union_len > 0 else 0.0

    res_len_log = math.log1p(len(res_norm))
    jd_len_log = math.log1p(len(jd_norm))
    len_ratio = len(res_norm) / max(1.0, float(len(jd_norm)))

    return {
        "resume_profile": res_prof,
        "jd_requirements": jd_reqs,
        "matched_skills": matched_all,
        "matched_mandatory_skills": matched_mand,
        "missing_mandatory_skills": missing_mand,
        "matched_optional_skills": matched_opt,
        "missing_optional_skills": missing_opt,
        "extra_candidate_skills": extra_cand,
        "features": {
            "jaccard_token_overlap": jaccard,
            "skill_coverage": skill_cov,
            "mandatory_skill_coverage": mand_cov,
            "optional_skill_coverage": opt_cov,
            "matched_skill_count": float(len(matched_all)),
            "missing_mandatory_count": float(len(missing_mand)),
            "extra_candidate_skill_count": float(len(extra_cand)),
            "cand_exp_known": cand_exp_known,
            "req_exp_known": req_exp_known,
            "cand_exp_years": cand_exp_val,
            "req_exp_years": req_exp_val,
            "exp_diff": exp_diff,
            "exp_meets_req": exp_meets,
            "cand_edu_known": cand_edu_known,
            "req_edu_known": req_edu_known,
            "cand_edu_rank": float(max(0, cand_edu_rank)),
            "req_edu_rank": float(max(0, req_edu_rank)),
            "edu_diff": edu_diff,
            "edu_tech_relevant": edu_tech_flag,
            "resume_len_log": res_len_log,
            "jd_len_log": jd_len_log,
            "len_ratio": min(len_ratio, 10.0),
        },
    }


class PairFeatureExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer turning (resume_text, job_description) into ML features.

    Fits TF-IDF and TruncatedSVD exclusively on training pairs passed to .fit(),
    preventing any vocabulary or IDF leakage from validation/test sets.
    """

    def __init__(self, n_lsa_components: int = LSA_COMPONENTS, random_state: int = 42):
        self.n_lsa_components = n_lsa_components
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None) -> "PairFeatureExtractor":
        resumes, jds = _extract_pair_inputs(X)
        norm_resumes = [normalize_for_matching(t) for t in resumes]
        norm_jds = [normalize_for_matching(t) for t in jds]
        corpus = norm_resumes + norm_jds

        self.word_vectorizer_ = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=2000,
            min_df=2,
            stop_words="english",
            sublinear_tf=True,
        )
        word_matrix = self.word_vectorizer_.fit_transform(corpus)

        self.char_vectorizer_ = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=2500,
            min_df=3,
            sublinear_tf=True,
        )
        self.char_vectorizer_.fit(corpus)

        n_comp = min(self.n_lsa_components, max(1, word_matrix.shape[1] - 1))
        self.svd_ = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
        self.svd_.fit(word_matrix)
        return self

    def transform(self, X: Any) -> np.ndarray:
        resumes, jds = _extract_pair_inputs(X)
        norm_resumes = [normalize_for_matching(t) for t in resumes]
        norm_jds = [normalize_for_matching(t) for t in jds]

        w_res = self.word_vectorizer_.transform(norm_resumes)
        w_jd = self.word_vectorizer_.transform(norm_jds)
        word_cos = _rowwise_sparse_cosine(w_res, w_jd)

        c_res = self.char_vectorizer_.transform(norm_resumes)
        c_jd = self.char_vectorizer_.transform(norm_jds)
        char_cos = _rowwise_sparse_cosine(c_res, c_jd)

        lsa_res = self.svd_.transform(w_res)
        lsa_jd = self.svd_.transform(w_jd)

        rows: List[List[float]] = []
        for idx, (res_txt, jd_txt) in enumerate(zip(resumes, jds)):
            sig = compute_structured_pair_signals(res_txt, jd_txt)["features"]
            lsa_cos = _safe_cosine(lsa_res[idx], lsa_jd[idx])
            lsa_prod = (lsa_res[idx] * lsa_jd[idx]).tolist()
            # Pad if SVD had fewer components in tiny unit-test fixtures
            if len(lsa_prod) < self.n_lsa_components:
                lsa_prod = lsa_prod + [0.0] * (self.n_lsa_components - len(lsa_prod))

            row = [
                float(word_cos[idx]),
                float(char_cos[idx]),
                float(lsa_cos),
                sig["jaccard_token_overlap"],
                sig["skill_coverage"],
                sig["mandatory_skill_coverage"],
                sig["optional_skill_coverage"],
                sig["matched_skill_count"],
                sig["missing_mandatory_count"],
                sig["extra_candidate_skill_count"],
                sig["cand_exp_known"],
                sig["req_exp_known"],
                sig["cand_exp_years"],
                sig["req_exp_years"],
                sig["exp_diff"],
                sig["exp_meets_req"],
                sig["cand_edu_known"],
                sig["req_edu_known"],
                sig["cand_edu_rank"],
                sig["req_edu_rank"],
                sig["edu_diff"],
                sig["edu_tech_relevant"],
                sig["resume_len_log"],
                sig["jd_len_log"],
                sig["len_ratio"],
            ] + [float(v) for v in lsa_prod[: self.n_lsa_components]]
            rows.append(row)

        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features: Any = None) -> List[str]:
        return list(BASE_FEATURE_NAMES)
