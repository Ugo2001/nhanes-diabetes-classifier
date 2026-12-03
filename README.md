# NHANES Diabetes Classification

A survey-aware analysis of agreement and disagreement between HbA1c- and fasting plasma glucose (FPG)-based glycaemic classification, alongside development and technical assessment of a provisional three-class logistic-regression model using NHANES 2017–2018 (J-cycle) data.

> **Research use only.** This project is not a diagnostic system and is not approved for screening, treatment decisions, clinical decision support, or production use. Independent external validation, clinical validity, and clinical utility have not been established.

## Project overview

The repository contains Python and R scripts, analysis outputs, reports, a Streamlit application source file, and a standalone inference utility.

The work has two related but distinct analytical tracks:

1. **Classification-agreement analysis:** compares HbA1c- and FPG-based categories in the adult fasting-laboratory cohort, accounting for the NHANES complex survey design.
2. **Provisional prediction model:** fits a three-class logistic-regression model to the frozen modelling cohort, with **A1C_Class** as the target, and documents its cross-validation evidence and a separate new-record inference utility.

The agreement cohort and model-training cohort are not interchangeable. Their sample sizes differ because they use different analytical inclusion and completeness requirements.

## Key findings

### HbA1c–FPG agreement

The final agreement-analysis cohort contained **2,292 adults** with both laboratory measurements and positive fasting subsample weights.

| Measure | Result |
|---|---:|
| Unweighted agreement | 61.52% (1,410 participants) |
| Unweighted disagreement | 38.48% (882 participants) |
| Survey-weighted agreement | 58.33% (95% CI 54.53%–62.13%) |
| Survey-weighted FPG-higher classification | 35.34% (95% CI 31.60%–39.09%) |
| Survey-weighted HbA1c-higher classification | 6.33% (95% CI 4.67%–7.99%) |

The weighted directional-disagreement estimates describe the direction of category disagreement between the two measures in this analytical cohort. They should not be interpreted as population prevalence estimates of diabetes or prediabetes.

The survey design used **15 strata and 30 stratum–PSU combinations**. The report presents residual-degrees-of-freedom inference as its primary specification and full-design-degrees-of-freedom results as supplementary comparisons.

### Provisional three-class model

The final Step27 logistic-regression fit used **2,254 records** in the frozen modelling cohort. Its target is **A1C_Class**; its six predictors are **RIDAGEYR**, **BMXBMI**, **RIAGENDR**, **RIDRETH1**, **DMDEDUC2**, and **DMDMARTL**.

Pooled class-level results from the documented evaluation are:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Diabetes | 0.337 | 0.409 | 0.370 |
| Normal | 0.783 | 0.662 | 0.717 |
| Prediabetes | 0.408 | 0.476 | 0.440 |

The five-fold evaluation summary reported an unweighted Macro-F1 mean of **0.5062** (SD 0.0121) and a survey-weighted Macro-F1 mean of **0.4951** (SD 0.0437). Performance was stronger for the Normal class than for Diabetes and Prediabetes.

The final fit was unweighted: NHANES survey weights were **not** supplied as model-fitting sample weights. Class-specific decision multipliers (Diabetes 3.00, Normal 1.00, Prediabetes 1.75) are applied to raw class probabilities by the inference utility. The resulting adjusted scores are decision scores, **not calibrated probabilities**.

The agreement cohort size (2,292), BMI complete-case cohort size (2,255), and model-training cohort size (2,254) refer to different analysis populations. See the statistical report and model card for their definitions.

## Repository contents

| Path | Purpose |
|---|---|
| **app.py** | Streamlit application source |
| **scripts/** | Data audits, cohort reconstruction, survey analysis, modelling, and inference scripts |
| **results/** | Committed aggregate analysis outputs |
| **reports/** | Statistical report, model card, inference audit, user guide, and consistency audit |
| **audits/** | Data-integrity and model-selection audit records |
| **requirements.txt** | Pinned Python dependencies |
| **PROJECT_CLOSURE_REPORT.md** | Project closure record, implementation provenance, and outstanding limitations |

### Important data and artifact exclusions

Raw NHANES files, participant-level processed data, and generated model artifacts are excluded from version control. In particular, **data/raw/**, **data/processed/**, and **data/model_outputs/** are ignored by **.gitignore**.

**The trained pipeline and its metadata are not included in this public repository.** The inference utility and application source are present, but a fresh clone does not contain the files they load from:

**data/model_outputs/step27_final_logistic_regression/**

Consequently, the inference command and application are not immediately runnable from a fresh clone. The required model pipeline and metadata must be supplied locally through an appropriately controlled process before using either component. Participant-level NHANES data should not be committed.

## Environment setup

The recorded development environment was Python 3.11.9 on Windows. From the repository root:

\`\`\`bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
\`\`\`

The survey-weighted analyses also used **R 4.6.2** and the **survey 4.5** package. These R dependencies are separate from **requirements.txt** and must be installed independently.

The repository does not claim that a single command reproduces every data-preparation, survey-analysis, modelling, and report-generation step from raw NHANES files. Consult the scripts and project closure report for the documented workflow and provenance limitations.

## Statistical analysis

The statistical report documents cohort construction, laboratory classification thresholds, survey-weighted agreement estimates, subgroup analyses, confidence intervals, and the two denominator-degrees-of-freedom approaches.

- [Revised statistical analysis report (DOCX)](reports/nhanes_statistical_analysis_report_revised.docx)
- [Final consistency audit (TXT)](reports/final_consistency_audit.txt)
- [Model-selection decision record](audits/model_selection_decision_record.md)

The analysis uses NHANES 2017–2018 J-cycle files. Source data are not redistributed in this repository; obtain them from the [CDC NHANES 2017–2018 survey cycle](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2017).

## Model documentation and evaluation

- [Provisional logistic-regression model card](reports/model_card_provisional_logistic_regression.md)
- [New-record inference implementation audit](reports/inference_implementation_audit.md)
- [New-record inference user guide](reports/predict_new_records_user_guide.md)
- [Project closure report](PROJECT_CLOSURE_REPORT.md)

### Step27 script status

- **scripts/step27_fit_final_logistic_regression.py** is the **historical Step27 model-fitting script**, as confirmed by the project owner.
- **scripts/step27_fit_final_logistic_regression_A4_safe.py** is a later experimental successor candidate. Its isolated artifact-validation run failed because the validator attempted to read two JSON artifacts before the script had created them. Publication did not complete. It has not been repaired and revalidated, and must not be treated as an operational replacement.

The closure report records that the historical script completed an isolated reproducibility run against the frozen modelling cohort and passed saved-pipeline reload checks. This does not recover a contemporaneous execution log from the original model-fitting date.

## New-record inference

The standalone utility is **scripts/predict_new_records.py**. It expects a CSV containing these six predictor columns:

| Column | Type |
|---|---|
| **RIDAGEYR** | Numeric |
| **BMXBMI** | Numeric |
| **RIAGENDR** | Categorical code |
| **RIDRETH1** | Categorical code |
| **DMDEDUC2** | Categorical code |
| **DMDMARTL** | Categorical code |

The utility preserves additional input columns, applies the saved preprocessing pipeline, reports raw probabilities and adjusted decision scores separately, and rejects categorical values outside the fitted levels. Missing values are handled by the fitted imputers for the tested input patterns.

After the required model artifacts have been supplied to the expected local directory, run from the repository root:

\`\`\`bat
.venv\Scripts\python.exe scripts\predict_new_records.py --input input_records.csv --output prediction_results.csv
\`\`\`

The documented synthetic smoke tests passed for complete records, tested missing-value patterns, and rejection of an unseen categorical code. These tests establish technical operation for the tested cases only; they do not establish predictive accuracy on independent real-world data or clinical suitability. See the inference audit and user guide for details.

## Streamlit application

The application source is **app.py**. Its launch command is:

\`\`\`bat
streamlit run app.py
\`\`\`

The project closure record documents a local application check: the Streamlit server was started, the health endpoint returned **ok**, the browser interface rendered, and prediction interaction had been tested in the earlier project workflow. Prediction interaction was not repeated during the final closure audit.

This is a record of local testing, **not** a claim that an application is currently running, publicly hosted, or deployed. The app also depends on the local model artifacts described above.

## Reproducibility, provenance, and limitations

- The historical Step27 script was identified by the project owner and completed an isolated run against the frozen modelling cohort. Five of six compared artifacts were byte-for-byte identical; the metadata JSON differed in its time-dependent training timestamp, with the remaining content reported as equivalent.
- The frozen modelling cohort SHA-256 recorded in the model card and closure report is **6345be3322582617a260c76fb8e0473bb25b090e5daca37d8e9244d965564635**.
- The exact historical execution log from the original model-fitting date was not recovered.
- The report-generation provenance is not fully established. The closure report also records outstanding validation weaknesses in the replacement report generator.
- The A4-safe successor candidate has a known validation-order defect and has not passed a complete isolated publication test.
- The model was fitted without survey sample weights. Survey-weighted evaluation metrics do not change that training choice.
- The final full-cohort model fit is not an independent performance evaluation.
- External validation, calibration suitability, clinical validity, clinical utility, and formal clinical or production approval have not been established.

## Intended use and safety

This repository is an academic/research software project for analysis and technical evaluation. It is not a medical device, diagnostic system, or substitute for laboratory testing and professional medical assessment. Do not use its outputs to make individual diagnosis, screening, or treatment decisions.

## Citation and data provenance

The source data are from the U.S. National Health and Nutrition Examination Survey (NHANES), 2017–2018 cycle. Refer to the [CDC NHANES documentation](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2017) for dataset documentation and data-use information. Cite the relevant NHANES datasets and documentation when reusing the data or results.

---

**Project phase status:** Closed for the documented phase. Future work such as repairing and validating the A4-safe candidate, hardening report-generation checks, or conducting independent external validation should be treated as a new phase.
