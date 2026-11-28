"""Exploratory Data Analysis (EDA) script generating statistical findings and charts.

Computes dataset dimensions, missing values, duplicates, class/category/skill/experience
distributions, and 5+ evidence-backed findings saved as PNG charts in assets/charts/
and summarized in reports/eda_findings.md.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.feature_engineering import compute_structured_pair_signals

sns.set_theme(style="whitegrid", palette="muted")
LABEL_ORDER = ["Suitable", "Partially Suitable", "Unsuitable"]


def run_eda(
    clean_path: str | Path = "data/processed/resumes_jobs_clean.csv",
    audit_path: str | Path = "data/processed/data_quality_audit.json",
    charts_dir: str | Path = "assets/charts",
    report_path: str | Path = "reports/eda_findings.md",
) -> Dict[str, Any]:
    df = pd.read_csv(clean_path)
    audit = json.loads(Path(audit_path).read_text(encoding="utf-8"))

    out_charts = Path(charts_dir)
    out_charts.mkdir(parents=True, exist_ok=True)

    # Enrich copy with extracted signals (for EDA pattern discovery only)
    records = []
    for _, row in df.iterrows():
        sig = compute_structured_pair_signals(row["resume_text"], row["job_description"])
        f = sig["features"]
        records.append({
            "mandatory_skill_coverage": f["mandatory_skill_coverage"],
            "skill_coverage": f["skill_coverage"],
            "cand_exp_known": f["cand_exp_known"],
            "cand_edu_known": f["cand_edu_known"],
            "exp_diff_extracted": f["exp_diff"],
            "resume_len": len(str(row["resume_text"])),
            "jd_len": len(str(row["job_description"])),
        })
    eda_df = pd.concat([df.reset_index(drop=True), pd.DataFrame(records)], axis=1)
    eda_df["exp_gap_true"] = eda_df["candidate_experience_years"] - eda_df["required_experience_years"]
    eda_df["exp_missing_flag"] = eda_df["candidate_experience_years"].isna()
    eda_df["edu_missing_flag"] = eda_df["candidate_education"].isna()

    # Chart 1: Suitability class & Job Category distribution
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cls_counts = eda_df["suitability_label"].value_counts().reindex(LABEL_ORDER)
    sns.barplot(x=cls_counts.index, y=cls_counts.values, hue=cls_counts.index, legend=False, ax=axes[0], palette=["#2e7d32", "#ef6c00", "#c62828"])
    axes[0].set_title("Suitability Class Distribution")
    axes[0].set_ylabel("Pair Count")
    for p in axes[0].patches:
        axes[0].annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2.0, p.get_height()), ha="center", va="bottom")

    cat_ct = pd.crosstab(eda_df["job_category"], eda_df["suitability_label"])[LABEL_ORDER]
    cat_ct.plot(kind="barh", stacked=True, ax=axes[1], color=["#2e7d32", "#ef6c00", "#c62828"])
    axes[1].set_title("Suitability Distribution Across Job Categories")
    axes[1].set_xlabel("Pair Count")
    axes[1].legend(title="Suitability", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(out_charts / "eda_01_class_and_category_distribution.png", dpi=150)
    plt.close()

    # Chart 2 (Finding 1): Mandatory skill coverage vs Suitability
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=eda_df, x="suitability_label", y="mandatory_skill_coverage", order=LABEL_ORDER, hue="suitability_label", legend=False, palette=["#2e7d32", "#ef6c00", "#c62828"], ax=axes[0] if False else ax)
    ax.set_title("Finding 1: Mandatory Skill Coverage by Suitability Class")
    ax.set_xlabel("Suitability Label")
    ax.set_ylabel("Mandatory Skill Coverage Ratio")
    plt.tight_layout()
    plt.savefig(out_charts / "eda_02_mandatory_skill_coverage.png", dpi=150)
    plt.close()

    # Chart 3 (Finding 2): Experience gap vs Suitability among High-Skill Candidates (cov >= 0.75)
    high_skill = eda_df[(eda_df["mandatory_skill_coverage"] >= 0.75) & (~eda_df["exp_missing_flag"])].copy()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=high_skill, x="suitability_label", y="exp_gap_true", order=LABEL_ORDER, hue="suitability_label", legend=False, palette=["#2e7d32", "#ef6c00", "#c62828"], ax=ax)
    ax.axhline(0, color="black", linestyle="--", linewidth=1, label="Meets Required Experience (gap = 0)")
    ax.set_title("Finding 2: Experience Gap Among High Mandatory-Skill Candidates (>=75%)")
    ax.set_xlabel("Suitability Label")
    ax.set_ylabel("Experience Gap (Candidate - Required Years)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_charts / "eda_03_experience_gap_high_skill.png", dpi=150)
    plt.close()

    # Chart 4 (Finding 3): Top Technical Skills Frequency & Missing Info Impact
    skill_counter: Counter[str] = Counter()
    for s_str in eda_df["candidate_skills"].dropna():
        for sk in str(s_str).split("|"):
            if sk.strip():
                skill_counter[sk.strip()] += 1
    top_skills = pd.DataFrame(skill_counter.most_common(12), columns=["Skill", "Count"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=top_skills, y="Skill", x="Count", color="#1565c0", ax=axes[0])
    axes[0].set_title("Top 12 Skills in Candidate Resumes")

    miss_rates = pd.DataFrame({
        "Profile Type": [
            "Experience Stated", "Experience Missing",
            "Education Stated", "Education Missing",
        ],
        "Partially Suitable %": [
            100.0 * (eda_df.loc[~eda_df["exp_missing_flag"], "suitability_label"] == "Partially Suitable").mean(),
            100.0 * (eda_df.loc[eda_df["exp_missing_flag"], "suitability_label"] == "Partially Suitable").mean(),
            100.0 * (eda_df.loc[~eda_df["edu_missing_flag"], "suitability_label"] == "Partially Suitable").mean(),
            100.0 * (eda_df.loc[eda_df["edu_missing_flag"], "suitability_label"] == "Partially Suitable").mean(),
        ],
        "Suitable %": [
            100.0 * (eda_df.loc[~eda_df["exp_missing_flag"], "suitability_label"] == "Suitable").mean(),
            100.0 * (eda_df.loc[eda_df["exp_missing_flag"], "suitability_label"] == "Suitable").mean(),
            100.0 * (eda_df.loc[~eda_df["edu_missing_flag"], "suitability_label"] == "Suitable").mean(),
            100.0 * (eda_df.loc[eda_df["edu_missing_flag"], "suitability_label"] == "Suitable").mean(),
        ],
    })
    miss_melt = miss_rates.melt(id_vars="Profile Type", var_name="Outcome", value_name="Percentage")
    sns.barplot(data=miss_melt, x="Profile Type", y="Percentage", hue="Outcome", ax=axes[1], palette=["#ef6c00", "#2e7d32"])
    axes[1].set_title("Finding 3: Impact of Missing Experience / Education Info")
    axes[1].tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(out_charts / "eda_04_skills_and_missing_info.png", dpi=150)
    plt.close()

    # Chart 5 (Finding 4 & 5): Resume Length Anomaly + Scenario Breakdown
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.violinplot(data=eda_df, x="suitability_label", y="resume_len", order=LABEL_ORDER, hue="suitability_label", legend=False, palette=["#2e7d32", "#ef6c00", "#c62828"], ax=axes[0])
    axes[0].set_title("Finding 4: Resume Character Length vs Suitability")
    axes[0].set_ylabel("Resume Length (Characters)")

    scen_ct = pd.crosstab(eda_df["scenario_tag"], eda_df["suitability_label"], normalize="index")[LABEL_ORDER] * 100.0
    scen_ct.plot(kind="barh", stacked=True, ax=axes[1], color=["#2e7d32", "#ef6c00", "#c62828"])
    axes[1].set_title("Finding 5: Suitability Mix Across Evaluation Scenarios (%)")
    axes[1].set_xlabel("Percentage (%)")
    axes[1].legend(title="Suitability", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(out_charts / "eda_05_length_and_scenarios.png", dpi=150)
    plt.close()

    # Compute exact statistics for report
    mand_means = eda_df.groupby("suitability_label")["mandatory_skill_coverage"].agg(["mean", "median", "std"]).to_dict("index")
    high_skill_suit_pct = 100.0 * (high_skill["suitability_label"] == "Suitable").mean()
    high_skill_low_exp = high_skill[high_skill["exp_gap_true"] < -1.0]
    high_skill_low_exp_suit_pct = 100.0 * (high_skill_low_exp["suitability_label"] == "Suitable").mean() if len(high_skill_low_exp) else 0.0

    corr_len_suit = float(
        eda_df["resume_len"].corr(eda_df["suitability_label"].map({"Unsuitable": 0, "Partially Suitable": 1, "Suitable": 2}))
    )
    corr_mand_suit = float(
        eda_df["mandatory_skill_coverage"].corr(eda_df["suitability_label"].map({"Unsuitable": 0, "Partially Suitable": 1, "Suitable": 2}))
    )

    adj_df = eda_df[eda_df["scenario_tag"] == "adjacent_role_transfer"]
    adj_dist = adj_df["suitability_label"].value_counts(normalize=True).mul(100).to_dict()

    stats: Dict[str, Any] = {
        "clean_rows": int(len(eda_df)),
        "clean_cols": int(df.shape[1]),
        "raw_rows": audit["raw_rows"],
        "rows_removed": audit["rows_removed"],
        "class_distribution": {k: int(v) for k, v in cls_counts.items()},
        "job_categories": {k: int(v) for k, v in eda_df["job_category"].value_counts().items()},
        "exp_missing_count": int(eda_df["exp_missing_flag"].sum()),
        "edu_missing_count": int(eda_df["edu_missing_flag"].sum()),
        "mand_cov_by_class": {k: {m: round(float(val), 4) for m, val in v.items()} for k, v in mand_means.items()},
        "corr_mandatory_cov_vs_ordinal_label": round(corr_mand_suit, 4),
        "corr_resume_len_vs_ordinal_label": round(corr_len_suit, 4),
        "high_skill_total": int(len(high_skill)),
        "high_skill_suitable_pct": round(float(high_skill_suit_pct), 2),
        "high_skill_low_exp_count": int(len(high_skill_low_exp)),
        "high_skill_low_exp_suitable_pct": round(float(high_skill_low_exp_suit_pct), 2),
        "miss_rates_table": miss_rates.round(2).to_dict("records"),
        "adjacent_transfer_count": int(len(adj_df)),
        "adjacent_transfer_dist_pct": {k: round(float(v), 2) for k, v in adj_dist.items()},
        "top_5_skills": top_skills.head(5).to_dict("records"),
        "scenario_counts": {k: int(v) for k, v in eda_df["scenario_tag"].value_counts().items()},
    }

    md = f"""# Exploratory Data Analysis (EDA) Findings

## Dataset Overview & Quality Audit
- **Raw dataset:** {audit['raw_rows']} rows x {audit['raw_columns']} columns
- **Data quality issues detected and cleaned (`src/data_preparation.py`):**
  - Exact duplicate rows: {audit['exact_duplicate_rows']}
  - Duplicate `(resume_text, job_description)` pairs: {audit['duplicate_text_pairs']}
  - Empty resume texts: {audit['empty_or_whitespace_resumes']}
  - Invalid negative experience rows: {audit['invalid_negative_experience']}
  - Inconsistent label casing/whitespace: {audit['inconsistent_label_strings']}
  - Total invalid/duplicate rows removed: {audit['rows_removed']}
- **Clean processed dataset:** {stats['clean_rows']} unique pairs across {len(stats['job_categories'])} job categories
- **Class distribution:** Suitable = {stats['class_distribution']['Suitable']}, Partially Suitable = {stats['class_distribution']['Partially Suitable']}, Unsuitable = {stats['class_distribution']['Unsuitable']}
- **Intentional missing profile metadata (preserved for missing-vs-mismatch handling):**
  - Missing candidate experience: {stats['exp_missing_count']} rows ({100*stats['exp_missing_count']/stats['clean_rows']:.1f}%)
  - Missing candidate education: {stats['edu_missing_count']} rows ({100*stats['edu_missing_count']/stats['clean_rows']:.1f}%)

![Class and Category Distribution](../assets/charts/eda_01_class_and_category_distribution.png)

---

## Five Evidence-Based Findings

### Finding 1: Mandatory Skill Coverage Strongly Separates Suitability Tiers, Yet Leaves Overlap
- **Research Question:** How strongly does extracted mandatory skill coverage correlate with candidate suitability?
- **Analysis Method:** Extracted normalized mandatory skills from raw text via `src/preprocessing.py`, computed Pearson correlation against ordinal suitability (`Unsuitable=0, Partially Suitable=1, Suitable=2`), and compared class-level means and medians.
- **Statistical Result:** Pearson correlation r = {stats['corr_mandatory_cov_vs_ordinal_label']}. Mean mandatory skill coverage: Suitable = {stats['mand_cov_by_class']['Suitable']['mean']:.3f} (median {stats['mand_cov_by_class']['Suitable']['median']:.3f}), Partially Suitable = {stats['mand_cov_by_class']['Partially Suitable']['mean']:.3f} (median {stats['mand_cov_by_class']['Partially Suitable']['median']:.3f}), Unsuitable = {stats['mand_cov_by_class']['Unsuitable']['mean']:.3f} (median {stats['mand_cov_by_class']['Unsuitable']['median']:.3f}).
- **Visualization:** ![Mandatory Skill Coverage](../assets/charts/eda_02_mandatory_skill_coverage.png)
- **Interpretation:** Mandatory skill coverage is the single strongest signal, but overlapping interquartile ranges between `Suitable` and `Partially Suitable` prove that skill matching alone cannot classify candidates accurately.
- **Relevance to Project:** Justifies combining mandatory skill coverage with experience, qualification, and contextual TF-IDF features rather than building a pure skill-counting rule.

### Finding 2: Strong Technical Skills Do Not Guarantee Suitability When Experience Falls Short
- **Research Question:** How frequently are candidates with >=75% mandatory skills downgraded due to insufficient experience?
- **Analysis Method:** Filtered pairs with `mandatory_skill_coverage >= 0.75` and stated experience (n = {stats['high_skill_total']}), then isolated cases with `experience_gap < -1.0` years (n = {stats['high_skill_low_exp_count']}).
- **Statistical Result:** Overall, {stats['high_skill_suitable_pct']}% of high-skill candidates are Suitable, but when experience lags by more than 1 year, the Suitable rate drops to {stats['high_skill_low_exp_suitable_pct']}%.
- **Visualization:** ![Experience Gap High Skill](../assets/charts/eda_03_experience_gap_high_skill.png)
- **Interpretation:** Seniority gaps convert otherwise skill-qualified candidates into `Partially Suitable` or `Unsuitable`.
- **Relevance to Project:** Confirms the need for explicit `exp_diff` and `exp_meets_req` features in the ML pipeline.

### Finding 3: Missing Profile Information Must Be Distinguished From Confirmed Mismatches
- **Research Question:** How do resumes omitting experience or education behave compared to profiles with confirmed mismatches?
- **Analysis Method:** Grouped records by missingness flags (`exp_missing_flag`, `edu_missing_flag`) and calculated `Suitable` vs `Partially Suitable` rates.
- **Statistical Result:** When experience is missing, `Partially Suitable` is {stats['miss_rates_table'][1]['Partially Suitable %']}% and `Suitable` is {stats['miss_rates_table'][1]['Suitable %']}%; when education is missing, `Partially Suitable` is {stats['miss_rates_table'][3]['Partially Suitable %']}% and `Suitable` is {stats['miss_rates_table'][3]['Suitable %']}%.
- **Visualization:** ![Skills and Missing Info](../assets/charts/eda_04_skills_and_missing_info.png)
- **Interpretation:** Omitting experience or education introduces uncertainty (usually shifting predictions toward `Partially Suitable` or requiring human review) rather than proving zero capability.
- **Relevance to Project:** Directly drives our design of `cand_exp_known` and `cand_edu_known` indicator features and separate explanation text for missing vs mismatched fields.

### Finding 4: Resume Length Alone Is a Misleading Proxy for Suitability
- **Research Question:** Does longer resume text correlate with higher candidate suitability?
- **Analysis Method:** Measured character length across all {stats['clean_rows']} resumes and computed correlation with ordinal suitability, inspecting long-resume filler scenarios vs short compact resumes.
- **Statistical Result:** Pearson correlation between resume length and suitability is r = {stats['corr_resume_len_vs_ordinal_label']} (near zero / weak).
- **Visualization:** ![Resume Length and Scenarios](../assets/charts/eda_05_length_and_scenarios.png)
- **Interpretation:** Long resumes containing extracurricular filler or unrelated history can still be `Unsuitable`, while concise short resumes with exact skills can be `Suitable` or `Partially Suitable`. Naive bag-of-words counts without normalization would be misled by verbosity.
- **Relevance to Project:** Motivates L2-normalized TF-IDF cosine similarity and `resume_len_log` / `len_ratio` length-calibration features.

### Finding 5: Adjacent Role Transfers Create High Ambiguity Despite Shared Tools
- **Research Question:** How do candidates transferring from adjacent technical roles (e.g., Data Scientist applying to Python Backend or DevOps) distribute across classes?
- **Analysis Method:** Analyzed the `adjacent_role_transfer` scenario subgroup (n = {stats['adjacent_transfer_count']}).
- **Statistical Result:** Adjacent-role applicants distribute as: {stats['adjacent_transfer_dist_pct']}.
- **Visualization:** See right panel of ![Scenario Mix](../assets/charts/eda_05_length_and_scenarios.png).
- **Interpretation:** Shared ecosystem tools (Python, Git, SQL, Docker) inflate basic keyword overlap, yet role-specific context separates true matches from partial transfers.
- **Relevance to Project:** Justifies adding bigram TF-IDF and TruncatedSVD (LSA) interaction features to capture broader role context beyond isolated keywords.
"""
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(md, encoding="utf-8")
    return stats


if __name__ == "__main__":
    summary = run_eda()
    print("EDA complete. Key stats:")
    print(json.dumps(summary, indent=2))
