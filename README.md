# Customer Fraud Detection — Binary Classification

## Project contents

- `Customer_Fraud_Detection_Binary_Classification.ipynb` — complete executed Jupyter Notebook.
- `data/customer_fraud_synthetic.csv` — generated educational dataset.
- `generate_synthetic_dataset.py` — reproducible dataset generator.
- `outputs/customer_fraud_cleaned.csv` — cleaned/imputed feature dataset with target and customer ID.
- `outputs/model_comparison_validation.csv` — validation results used for model selection.
- `outputs/model_comparison_test.csv` — final held-out test comparison.
- `outputs/sample_test_predictions.csv` — test customer predictions from the selected model.
- `outputs/best_customer_fraud_model_bundle.joblib` — selected model plus preprocessing objects.
- `RESULTS_SUMMARY.md` — measured metrics and project notes.

## Dataset note — please read

The course-provided dataset was not available to download. Therefore, `customer_fraud_synthetic.csv` is a **synthetic dataset created for practice** and is not real customer/banking data. The notebook results are actual runs on this generated dataset only. Do not present these metrics as performance on the teacher's original dataset or use the model for real fraud decisions. Replace the CSV with the original course dataset when it becomes available, then rerun the notebook.

## Run the notebook

1. Extract the ZIP file.
2. Open the project folder in Jupyter Notebook, JupyterLab, or Google Colab.
3. Open `Customer_Fraud_Detection_Binary_Classification.ipynb`.
4. Run cells from top to bottom. The first setup cell installs the required libraries.

## Methods included

Column-wise EDA and visualizations, missing-value audit, duplicate removal, outlier detection and train-only percentile capping, `customer_since` date feature engineering, identifier exclusion (`customer_id`), stratified train/validation/test splitting, training-only imputation, SMOTENC for mixed categorical/numeric imbalance handling, One-Hot Encoding, StandardScaler, Decision Tree, Random Forest, XGBoost, threshold selection on validation data, classification reports, confusion matrices, model comparison, final predictions, and best-model export.

## Suggested GitHub repository name

`customer-fraud-detection-binary-classification`
