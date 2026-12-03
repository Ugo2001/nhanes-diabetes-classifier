# NHANES Diabetes Classification
## New-Record Inference User Guide

**Script:** `scripts\predict_new_records.py`
**Model:** Step27 Logistic Regression pipeline
**Status:** Technically tested on synthetic records; not approved for clinical use.

### 1. Purpose

This utility generates class predictions for new records using the saved Step27 Logistic Regression pipeline.

It applies the fitted preprocessing operations, generates raw class probabilities, applies the documented class-specific decision multipliers, and exports the results to CSV.

It does not train or refit the model.

### 2. Required input

The input must be a CSV file containing these six predictors:

| Variable | Type |
|---|---|
| RIDAGEYR | Numeric |
| BMXBMI | Numeric |
| RIAGENDR | Categorical |
| RIDRETH1 | Categorical |
| DMDEDUC2 | Categorical |
| DMDMARTL | Categorical |

The script preserves additional input columns in the output, but they are not used as model predictors.

### 3. Categorical coding

The saved encoder contains the following fitted category levels:

| Variable | Accepted fitted levels |
|---|---|
| RIAGENDR | 1, 2 |
| RIDRETH1 | 1, 2, 3, 4, 5 |
| DMDEDUC2 | 1, 2, 3, 4, 5 |
| DMDMARTL | 1, 2, 3, 4, 5, 6 |

These are the categories observed by the fitted encoder. An unseen category is rejected by the inference script.

Confirm that incoming data use the same coding scheme as the training data before prediction.

### 4. Missing values

The saved pipeline performs imputation:

- Numeric predictors: training-set median imputation.
- Categorical predictors: training-set most-frequent-value imputation.

The inference script preserves missing values so the saved pipeline can apply these fitted imputers.

Do not substitute arbitrary values for missing observations.

### 5. Running the script

Run commands from the project root:

`C:\Users\UGO\OneDrive\Documents\nhanes-diabetes-classifier`

Command format:

```cmd
.venv\Scripts\python.exe scripts\predict_new_records.py --input input_records.csv --output prediction_results.csv
```

Replace the input and output filenames with the appropriate paths.

The saved model and metadata are loaded from:

`data\model_outputs\step27_final_logistic_regression`

### 6. Decision rule

The fitted classifier produces raw probabilities for:

- Diabetes
- Normal
- Prediabetes

The inference utility applies these multipliers:

| Class | Multiplier |
|---|---:|
| Diabetes | 3.00 |
| Normal | 1.00 |
| Prediabetes | 1.75 |

The adjusted scores are normalized and the class with the largest adjusted score is selected.

**Important:** Adjusted scores are decision scores, not calibrated probability estimates. Do not report them as calibrated probabilities.

### 7. Output structure

The output CSV retains the original input columns and appends:

- `RawProbability_Diabetes`
- `AdjustedScore_Diabetes`
- `RawProbability_Normal`
- `AdjustedScore_Normal`
- `RawProbability_Prediabetes`
- `AdjustedScore_Prediabetes`
- `Predicted_Class`

Raw probabilities and adjusted scores are reported separately.

### 8. Validation and error handling

The script checks:

- Required predictor columns.
- Duplicate column names.
- Numeric input validity.
- Non-finite numeric values.
- Categorical values against fitted encoder categories.
- Model class order.
- Raw probability validity and row sums.
- Adjusted-score validity and row sums.

An invalid or unseen categorical code causes an error rather than being silently accepted.

### 9. Model limitations

The model was developed using the NHANES complete-case modeling cohort. The final full-cohort fit is not an independent performance evaluation.

The documented class multipliers are based on nested outer-fold threshold selections. Their use does not establish clinical validity.

The smoke tests described in the accompanying inference audit used synthetic records. They establish basic technical operation, not accuracy on independent real-world data.

### 10. Intended-use restriction

This utility is for research and technical evaluation of the NHANES diabetes classification project.

It is not a diagnostic system, clinical decision-support system, or substitute for laboratory testing and professional medical assessment.

No clinical deployment approval or clinical readiness has been established.
