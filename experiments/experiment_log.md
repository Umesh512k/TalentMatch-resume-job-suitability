# Experiment Log

Chronological log of modeling experiments conducted on the cleaned 1,800-pair dataset (Train = 1440, Holdout Test = 360).

| Exp ID | Model Family | Tuned Hyperparameters | 5-Fold CV Macro F1 | Holdout Test Macro F1 | Holdout Accuracy | Decision |
|---|---|---|---:|---:|---:|---|
| EXP-01 | Dummy Classifier (Most Frequent Baseline) | `{'strategy': 'most_frequent'}` | 0.2087 | 0.2087 | 0.4556 | Baseline Reference |
| EXP-02 | Logistic Regression | `{'C': 0.25, 'class_weight': None}` | 0.7705 | 0.7868 | 0.7861 | Evaluated & Compared |
| EXP-03 | Random Forest | `{'class_weight': None, 'max_depth': 12, 'min_samples_leaf': 2, 'n_estimators': 250}` | 0.8118 | 0.8181 | 0.8194 | SELECTED (Final Model) |
| EXP-04 | Gradient Boosting | `{'learning_rate': 0.1, 'max_depth': 3, 'n_estimators': 200}` | 0.8116 | 0.8255 | 0.8194 | Evaluated & Compared |