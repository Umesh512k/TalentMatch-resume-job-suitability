# Final Model Evaluation Report

**Selected Model:** Random Forest
**Holdout Test Set Size:** 360 pairs (strictly unseen during feature fitting and model selection)

## Overall Test Metrics
- **Accuracy:** 0.8194
- **Macro Precision:** 0.8169
- **Macro Recall:** 0.8206
- **Macro F1-Score:** 0.8181
- **Weighted F1-Score:** 0.8177

## Classification Report (Holdout Test Set)
```text
                    precision    recall  f1-score   support

        Unsuitable       0.84      0.87      0.85        70
Partially Suitable       0.77      0.71      0.74       126
          Suitable       0.85      0.88      0.87       164

          accuracy                           0.82       360
         macro avg       0.82      0.82      0.82       360
      weighted avg       0.82      0.82      0.82       360

```

## Overfitting / Underfitting & Class Imbalance Check
- **CV Train Macro F1:** 0.9909
- **CV Validation Macro F1:** 0.8118
- **Holdout Test Macro F1:** 0.8181
- The small gap between CV validation and holdout test performance confirms that the feature pipeline generalizes well without overfitting to training quirks, and optimizing for Macro F1 ensured the minority `Unsuitable` class (19.4% of data) was not ignored.

![Confusion Matrix](../assets/charts/eval_confusion_matrix.png)

## Performance Across Job Categories
| job_category | n_test | accuracy | macro_f1 |
| --- | --- | --- | --- |
| DevOps / Cloud Engineer | 45 | 0.8889 | 0.8926 |
| Data Scientist | 45 | 0.8667 | 0.8635 |
| Data Analyst | 45 | 0.8222 | 0.85 |
| Python Developer | 44 | 0.8636 | 0.8452 |
| Software Engineer | 45 | 0.7778 | 0.7833 |
| Web Developer | 45 | 0.7778 | 0.7719 |
| Machine Learning Engineer | 46 | 0.7826 | 0.7715 |
| Java Developer | 45 | 0.7778 | 0.7703 |

![Category Performance](../assets/charts/eval_category_performance.png)

## Performance Across Difficult Scenarios
| scenario_tag | n_test | accuracy |
| --- | --- | --- |
| adjacent_role_transfer | 35 | 0.5143 |
| unfamiliar_skills | 22 | 0.7273 |
| missing_exp | 29 | 0.7586 |
| short_resume | 29 | 0.7931 |
| missing_edu | 28 | 0.8214 |
| good_exp_missing_mandatory | 25 | 0.84 |
| strong_skills_low_exp | 27 | 0.8519 |
| long_resume | 30 | 0.8667 |
| balanced_match | 59 | 0.8814 |
| unseen_job_title | 30 | 0.9 |
| poorly_formatted | 26 | 0.9231 |
| unrelated | 20 | 1.0 |

## Top Feature Importances
![Feature Importance](../assets/charts/eval_feature_importance.png)

*Note: Metrics reflect evaluation on our synthetic benchmark dataset and do not represent real-world ATS validation.*
