# Results Summary — Customer Fraud Detection

## Dataset description

- Rows in generated CSV: **15,012** (includes 12 intentional exact duplicate rows for cleaning practice).
- Unique records after duplicate removal: **15,000**.
- Columns in source CSV: **18**.
- Target: `is_fraudulent` (`0` = not fraudulent, `1` = fraudulent).
- Target counts in source CSV: **14,200 not fraudulent**, **812 fraudulent** (about **5.41%** fraud).
- Dataset type: **synthetic educational data**, not original class-provided or real customer data.

## Preprocessing decisions

- `customer_id` was retained only as an identifier for sample output and excluded from model features.
- `customer_since` was converted to `account_tenure_days`, `signup_year`, and `signup_month`; raw date text was dropped.
- Exact duplicates were removed; missing numerical values were median-imputed and missing categories were most-frequent-imputed.
- Numeric outliers were capped at training-set 1st/99th percentiles.
- The split was stratified into 70% train, 15% validation, and 15% test.
- `SMOTENC` was applied on the training partition only because the target was imbalanced and the data contains categorical columns.
- One-Hot Encoding was used for nominal categories. StandardScaler was fitted on training data and reused for validation/test.
- Each model's probability threshold was selected by validation F1, then held fixed for test evaluation.

## Validation comparison

| Model | Threshold | Accuracy | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.1697 | 0.9089 | 0.2893 | 0.4672 | **0.3574** | 0.8054 | 0.2828 |
| Random Forest | 0.2406 | 0.8858 | 0.2267 | 0.4590 | 0.3035 | 0.7728 | 0.2053 |
| Decision Tree | 0.1461 | 0.8356 | 0.1517 | 0.4426 | 0.2259 | 0.6729 | 0.1217 |

## Held-out test comparison

| Model | Threshold | Accuracy | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.1697 | **0.9098** | **0.2697** | 0.3967 | **0.3211** | 0.7869 | **0.2732** |
| Random Forest | 0.2406 | 0.8822 | 0.2209 | **0.4711** | 0.3008 | **0.8025** | 0.2721 |
| Decision Tree | 0.1461 | 0.8511 | 0.1635 | 0.4298 | 0.2369 | 0.6364 | 0.1466 |

## Best model and conclusion

**XGBoost** was selected because it achieved the highest validation fraud-class F1-score (**0.3574**). At its validation-selected threshold of **0.1697**, its held-out test metrics were:

- Accuracy: **90.98%**
- Precision (fraud class): **26.97%**
- Recall (fraud class): **39.67%**
- F1-score (fraud class): **0.3211**
- ROC-AUC: **0.7869**
- PR-AUC: **0.2732**

Random Forest achieved a higher test fraud recall (**47.11%**) but lower fraud precision and F1-score. Because fraud detection has a class imbalance and false negatives matter, the validation F1 criterion was used to select XGBoost as the balanced model for this assignment. In a real business, the decision threshold should be set using actual fraud costs and reviewed with real data.

**Limitation:** All numbers above come from a generated synthetic dataset. They are valid only as an execution demonstration of the requested ML workflow, not as a claim about a real-world fraud detection system.
