# Final Model Evaluation Report

**Selected Model:** Random Forest
**Holdout Test Set Size:** 360 pairs (strictly unseen during feature fitting and model selection)

## Overall Test Metrics
- **Accuracy:** 0.8278
- **Macro Precision:** 0.8242
- **Macro Recall:** 0.8301
- **Macro F1-Score:** 0.8264
- **Weighted F1-Score:** 0.8260

## Classification Report (Holdout Test Set)
```text
                    precision    recall  f1-score   support

        Unsuitable       0.84      0.89      0.86        70
Partially Suitable       0.78      0.71      0.74       126
          Suitable       0.86      0.89      0.87       164

          accuracy                           0.83       360
         macro avg       0.82      0.83      0.83       360
      weighted avg       0.83      0.83      0.83       360

```

## Overfitting / Underfitting & Class Imbalance Check
- **CV Train Macro F1:** 1.0000
- **CV Validation Macro F1:** 0.8154
- **Holdout Test Macro F1:** 0.8264
- **Diagnosis:** The near-zero gap between CV validation (`0.8154`) and holdout test (`0.8264`) confirms that the feature pipeline generalizes consistently to unseen data. However, the `0.1846` gap between CV Train (`1.0000`) and CV Validation (`0.8154`) indicates that depth-14 Random Forest trees memorize training boundary noise; stronger depth regularization (`max_depth=8..10`) or post-hoc calibration is a clear next improvement. Optimizing for Macro F1 with `class_weight="balanced"` ensured the minority `Unsuitable` class (19.4% of data) achieved 0.86 F1.

![Confusion Matrix](../assets/charts/eval_confusion_matrix.png)

## Performance Across Job Categories
| job_category | n_test | accuracy | macro_f1 |
| --- | --- | --- | --- |
| DevOps / Cloud Engineer | 45 | 0.8889 | 0.8897 |
| Data Scientist | 45 | 0.8667 | 0.8635 |
| Data Analyst | 45 | 0.8222 | 0.85 |
| Python Developer | 44 | 0.8636 | 0.8452 |
| Software Engineer | 45 | 0.8 | 0.8003 |
| Machine Learning Engineer | 46 | 0.8043 | 0.7997 |
| Web Developer | 45 | 0.8 | 0.7911 |
| Java Developer | 45 | 0.7778 | 0.7758 |

![Category Performance](../assets/charts/eval_category_performance.png)

## Performance Across Difficult Scenarios
| scenario_tag | n_test | accuracy |
| --- | --- | --- |
| adjacent_role_transfer | 35 | 0.5714 |
| unfamiliar_skills | 22 | 0.6818 |
| missing_exp | 29 | 0.7586 |
| short_resume | 29 | 0.7931 |
| strong_skills_low_exp | 27 | 0.8519 |
| missing_edu | 28 | 0.8571 |
| long_resume | 30 | 0.8667 |
| good_exp_missing_mandatory | 25 | 0.88 |
| balanced_match | 59 | 0.8814 |
| unseen_job_title | 30 | 0.9 |
| poorly_formatted | 26 | 0.9231 |
| unrelated | 20 | 1.0 |

## Top Feature Importances
![Feature Importance](../assets/charts/eval_feature_importance.png)

*Note: Metrics reflect evaluation on our synthetic benchmark dataset and do not represent real-world ATS validation.*
