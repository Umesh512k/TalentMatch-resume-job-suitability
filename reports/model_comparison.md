# Model Comparison Report

All candidate models were wrapped in identical leakage-free `Pipeline(PairFeatureExtractor -> StandardScaler -> Classifier)` objects and tuned via 5-fold Stratified Cross-Validation on the 80% training set (n = 1440). The 20% holdout test set (n = 360) was kept completely untouched until final evaluation.

## Cross-Validation & Holdout Test Results

| Model | Best Params | CV Macro F1 (mean ± std) | CV Weighted F1 | Train Macro F1 | Overfit Gap | Test Accuracy | Test Macro F1 | Test Weighted F1 | Fit Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy Classifier (Most Frequent Baseline) | `{'strategy': 'most_frequent'}` | 0.2087 ± 0.0004 | 0.2852 | 0.2087 | 0.0000 | 0.4556 | 0.2087 | 0.2852 | 0.03 |
| Logistic Regression | `{'C': 0.25, 'class_weight': None}` | 0.7705 ± 0.0101 | 0.7694 | 0.8033 | 0.0328 | 0.7861 | 0.7868 | 0.7850 | 0.91 |
| Random Forest | `{'class_weight': None, 'max_depth': 12, 'min_samples_leaf': 2, 'n_estimators': 250}` | 0.8118 ± 0.0235 | 0.8163 | 0.9909 | 0.1790 | 0.8194 | 0.8181 | 0.8177 | 32.11 |
| Gradient Boosting | `{'learning_rate': 0.1, 'max_depth': 3, 'n_estimators': 200}` | 0.8116 ± 0.0231 | 0.8173 | 0.9995 | 0.1878 | 0.8194 | 0.8255 | 0.8190 | 137.0 |

## Final Model Selection
- **Selected Model:** `Random Forest`
- **Why Selected:** Achieved the highest 5-fold CV Macro F1 (`0.8118`) — our leak-free selection criterion — and strong holdout Test Macro F1 (`0.8181`) while maintaining stable CV-to-Test generalization (`0.8118` -> `0.8181`) and tuning ~4.3x faster than Gradient Boosting (`32.11s` vs `137.0s`). Adding `min_samples_leaf=2` and `max_depth=12` also trimmed tree-level training variance (`1.0000` -> `0.9909` Train Macro F1; `0.1846` -> `0.1790` gap).

![Model Comparison](../assets/charts/eval_model_comparison.png)
