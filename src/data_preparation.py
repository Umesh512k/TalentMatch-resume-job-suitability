"""Data validation, quality cleaning, and preparation pipeline.

Reads raw dataset, detects and logs data quality issues (duplicates, empty texts,
invalid numeric values, label casing inconsistencies, missing values), cleans them,
and exports the processed dataset plus a JSON quality audit summary.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd

VALID_LABELS = {
    "suitable": "Suitable",
    "partially suitable": "Partially Suitable",
    "unsuitable": "Unsuitable",
}


def prepare_dataset(
    raw_path: str | Path = "data/raw/resumes_jobs_raw.csv",
    processed_path: str | Path = "data/processed/resumes_jobs_clean.csv",
    audit_path: str | Path = "data/processed/data_quality_audit.json",
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Audit raw data quality, clean invalid records, and save processed CSV."""
    raw_df = pd.read_csv(raw_path)

    audit: Dict[str, Any] = {
        "raw_rows": int(len(raw_df)),
        "raw_columns": int(raw_df.shape[1]),
        "missing_values_by_column": {
            col: int(raw_df[col].isna().sum()) for col in raw_df.columns
        },
        "exact_duplicate_rows": int(raw_df.duplicated().sum()),
        "duplicate_text_pairs": int(
            raw_df.duplicated(subset=["resume_text", "job_description"]).sum()
        ),
        "empty_or_whitespace_resumes": int(
            raw_df["resume_text"].fillna("").str.strip().eq("").sum()
        ),
        "empty_or_whitespace_jds": int(
            raw_df["job_description"].fillna("").str.strip().eq("").sum()
        ),
        "invalid_negative_experience": int(
            (raw_df["candidate_experience_years"].dropna() < 0).sum()
        ),
        "inconsistent_label_strings": int(
            (~raw_df["suitability_label"].astype(str).isin(VALID_LABELS.values())).sum()
        ),
    }

    df = raw_df.copy()

    # 1. Normalize label casing/whitespace
    df["suitability_label"] = (
        df["suitability_label"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(VALID_LABELS)
    )
    df = df.dropna(subset=["suitability_label"])

    # 2. Remove records with empty resume or job description text
    df["resume_text"] = df["resume_text"].fillna("").astype(str).str.strip()
    df["job_description"] = df["job_description"].fillna("").astype(str).str.strip()
    df = df[(df["resume_text"] != "") & (df["job_description"] != "")]

    # 3. Fix or remove invalid negative experience values
    df = df[
        df["candidate_experience_years"].isna()
        | (df["candidate_experience_years"] >= 0)
    ]

    # 4. Drop duplicate (resume_text, job_description) pairs to prevent leakage
    df = df.drop_duplicates(subset=["resume_text", "job_description"], keep="first")
    df = df.reset_index(drop=True)

    # 5. Reassign clean sequential pair IDs
    df["pair_id"] = [f"PAIR_{i + 1:04d}" for i in range(len(df))]

    # Note: Missing candidate_experience_years / candidate_education are intentionally
    # preserved as NaN in metadata so EDA can inspect real missingness patterns, while
    # the ML pipeline handles missing info safely from raw text.
    audit["clean_rows"] = int(len(df))
    audit["rows_removed"] = int(audit["raw_rows"] - audit["clean_rows"])
    audit["clean_missing_values_by_column"] = {
        col: int(df[col].isna().sum()) for col in df.columns
    }
    audit["clean_label_distribution"] = {
        str(k): int(v) for k, v in df["suitability_label"].value_counts().items()
    }

    out_csv = Path(processed_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    out_audit = Path(audit_path)
    out_audit.parent.mkdir(parents=True, exist_ok=True)
    out_audit.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    return df, audit


if __name__ == "__main__":
    clean_df, quality_audit = prepare_dataset()
    print(f"Cleaned dataset shape: {clean_df.shape}")
    print(json.dumps(quality_audit, indent=2))
