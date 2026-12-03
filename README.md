# NHANES Diabetes Classification

## Project purpose
This project uses NHANES 2017–2018 (J-cycle) data to examine agreement and disagreement between HbA1c-based and fasting plasma glucose (FPG)-based diabetes classification, and to develop and assess a provisional three-class logistic-regression classifier using `A1C_Class` as its target.

## Status and intended use
- Statistical analysis and model-evaluation workflows have been developed.
- A Step27 full-cohort logistic-regression pipeline and metadata are saved in `data/model_outputs/step27_final_logistic_regression/`.
- The standalone inference utility is `scripts/predict_new_records.py`.
- The inference utility passed the documented synthetic smoke tests. Those tests establish technical operation only for the tested cases.
- `app.py` is present; an interactive application launch is not claimed as verified here.
- Independent external validation, clinical validity, clinical utility, and clinical or production approval have not been established.

**Research use only. Not approved for diagnosis, screening, treatment decisions, or other clinical use.**

## Repository layout
| Path | Purpose |
|---|---|
| `app.py` | Streamlit application source |
| `scripts/` | Analysis, modelling, and inference scripts |
| `data/raw/` | Raw input data |
| `data/processed/` | Processed analysis data |
| `data/model_outputs/step27_final_logistic_regression/` | Saved model pipeline and metadata |
| `results/` | Analysis and modelling results |
| `reports/` | Reports, model card, audits, and user guide |
| `audits/` | Audit records |
| `requirements.txt` | Pinned Python requirements |

## Environment
The recorded environment is Python 3.11.9 on Windows. From the repository root:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Survey-weighted analysis also used R 4.6.2 and `survey` 4.5. These R dependencies are separate from `requirements.txt`.

## Statistical analysis
The project compares HbA1c and FPG classification and includes NHANES survey-aware analyses. See `reports/nhanes_statistical_analysis_report_revised.docx` and the relevant scripts for cohort definitions, variable handling, estimates, confidence intervals, and methods.

## Model summary
The provisional final model is the Step27 logistic-regression pipeline.
- Training cohort size recorded in the model card: **2,254**.
- Target: `A1C_Class`.
- Predictors: `RIDAGEYR`, `BMXBMI`, `RIAGENDR`, `RIDRETH1`, `DMDEDUC2`, and `DMDMARTL`.
- Numeric preprocessing: median imputation and standardization.
- Categorical preprocessing: most-frequent imputation and one-hot encoding.
- Class decision multipliers: Diabetes **3.00**, Normal **1.00**, Prediabetes **1.75**.

Multipliers are applied to raw model probabilities and the resulting scores are normalized before selecting the predicted class. **Adjusted scores are decision scores, not calibrated probabilities.** The model card records that survey weights/sample weights were not used to fit the model. Model outputs must not be interpreted as survey-population estimates.

## Scoring new records
The utility is `scripts/predict_new_records.py`. It loads the saved pipeline and metadata from `data/model_outputs/step27_final_logistic_regression/`.

Input CSV columns:
| Column | Type |
|---|---|
| `RIDAGEYR` | Numeric |
| `BMXBMI` | Numeric |
| `RIAGENDR` | Categorical code |
| `RIDRETH1` | Categorical code |
| `DMDEDUC2` | Categorical code |
| `DMDMARTL` | Categorical code |

Run from the repository root:

```bat
.venv\Scripts\python.exe scripts\predict_new_records.py --input input_records.csv --output prediction_results.csv
```

The output preserves input columns and adds raw class-probability columns, adjusted-score columns, and `Predicted_Class`. Missing values are processed through the fitted imputers. Categorical values must belong to the fitted levels; unseen levels are rejected. Consult `reports/predict_new_records_user_guide.docx` for exact output-column names and validation details, and `reports/inference_implementation_audit.docx` for the synthetic test record.

## Streamlit application
`app.py` is the application source. The launch command is:

```bat
streamlit run app.py
```

The presence of the source and launch command does not establish that the application has been launched or validated.

## Reproducibility and provenance
Python dependencies are pinned in `requirements.txt`. R and `survey` must be installed separately for the R analyses. The exact historical script version that generated the saved Step27 artifacts has not been conclusively established. There is no claim that one command reproduces every data-preparation, survey-analysis, modelling, and reporting step from raw inputs.

## Key documentation
- `reports/nhanes_statistical_analysis_report_revised.docx`
- `reports/model_card_provisional_logistic_regression.docx`
- `reports/inference_implementation_audit.docx`
- `reports/predict_new_records_user_guide.docx`

The three regenerated Word documents have adjacent `.md` source copies and `.original.md` preservation copies.

## Limitations and approval
Synthetic inference tests do not establish independent predictive performance or clinical suitability. External validation, clinical validity, clinical utility, and formal clinical or production approval remain unestablished.
