"""End-to-end reproducible training entry point.

Runs data generation/preparation if missing, executes EDA, trains and compares
baseline + 3 ML models via 5-fold CV, selects the winner without test leakage,
evaluates on the locked holdout test set, and saves model artifacts and reports.
"""

from __future__ import annotations

from pathlib import Path

from src.data_generation import generate_raw_dataset
from src.data_preparation import prepare_dataset
from src.eda import run_eda
from src.model_evaluation import evaluate_and_report
from src.model_training import train_and_select_models


def main() -> None:
    raw_path = Path("data/raw/resumes_jobs_raw.csv")
    clean_path = Path("data/processed/resumes_jobs_clean.csv")
    audit_path = Path("data/processed/data_quality_audit.json")

    if not raw_path.exists():
        print("[1/5] Generating synthetic raw dataset...")
        generate_raw_dataset(raw_path)
    else:
        print("[1/5] Raw dataset already present.")

    if not clean_path.exists() or not audit_path.exists():
        print("[2/5] Running data cleaning & quality audit...")
        prepare_dataset(raw_path, clean_path, audit_path)
    else:
        print("[2/5] Cleaned dataset already present.")

    print("[3/5] Running EDA and generating charts...")
    run_eda(clean_path, audit_path)

    print("[4/5] Training baseline + 3 ML models with 5-fold Stratified CV...")
    bundle = train_and_select_models(clean_path)

    print("[5/5] Evaluating models on locked holdout test set and writing reports...")
    summary = evaluate_and_report(bundle)

    winner = [r for r in summary["comparison"] if r["key"] == summary["selected_key"]][0]
    print("\nTraining & Evaluation Complete!")
    print(f"Selected Model: {winner['name']} ({winner['best_params']})")
    print(f"5-Fold CV Macro F1: {winner['cv_macro_f1_mean']:.4f} +- {winner['cv_macro_f1_std']:.4f}")
    print(f"Holdout Test Accuracy: {winner['test_accuracy']:.4f}")
    print(f"Holdout Test Macro F1: {winner['test_macro_f1']:.4f}")
    print(f"Holdout Test Weighted F1: {winner['test_weighted_f1']:.4f}")
    print("Saved trained model to: models/suitability_model.joblib")


if __name__ == "__main__":
    main()
