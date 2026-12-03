# Model Card: NHANES Diabetes Classification

**Model:** Logistic Regression
**Project step:** 27 — Final full-cohort fit
**Status:** Provisional model documentation
**Training date:** 20 November 2026
**Dataset:** NHANES primary modeling cohort
**Participants:** 2,254

---

## 1. Model overview

This model classifies participants into three categories using demographic and body-measurement predictors:

- Diabetes
- Normal
- Prediabetes

The model was fitted using Logistic Regression on the full frozen modeling cohort. It uses a preprocessing pipeline containing numeric imputation and scaling, categorical imputation and one-hot encoding, and the Logistic Regression classifier.

The model is a research classification artifact. Its outputs are not established as clinical diagnoses.

## 2. Intended use

The model is intended for:
- Research into classification of HbA1c-defined glycaemic categories.
- Internal analysis of model behaviour and class-specific classification performance.
- Further methodological evaluation and development.

It is not established for:
- Clinical diagnosis or treatment decisions.
- Independent patient-level risk assessment.
- Clinical screening without further validation.
- Deployment in a clinical or production environment.

## 3. Training cohort

| Characteristic | Value |
|---|---:|
| Participants | 2,254 |
| Diabetes | 342 |
| Normal | 1,219 |
| Prediabetes | 693 |

**Target variable:** `A1C_Class`

**Class order:** Diabetes, Normal, Prediabetes.

The training cohort is identified in the metadata as:

`data/processed/nhanes_primary_modeling_cohort.csv`

**Recorded cohort SHA-256:**

`6345be3322582617a260c76fb8e0473bb25b090e5daca37d8e9244d965564635`

## 4. Input features

The model uses six predictors.

| Feature | Type |
|---|---|
| RIDAGEYR | Numeric |
| BMXBMI | Numeric |
| RIAGENDR | Categorical |
| RIDRETH1 | Categorical |
| DMDEDUC2 | Categorical |
| DMDMARTL | Categorical |

The following fields are excluded from the predictor set:

`SEQN`, `WTSAF2YR`, `SDMVSTRA`, `SDMVPSU`, `Fold`, and `PSU_Group`.

Training sample weights were not supplied. Survey weights were not used as model predictors.

## 5. Preprocessing

| Component | Method |
|---|---|
| Numeric missing-value imputation | Median |
| Numeric scaling | StandardScaler |
| Categorical missing-value imputation | Most frequent |
| Categorical encoding | OneHotEncoder |
| One-hot reference category | First category dropped |
| Unknown categorical levels | Ignored |

The saved pipeline contains the preprocessing and classifier stages.

## 6. Model configuration

| Parameter | Value |
|---|---|
| Algorithm | Logistic Regression |
| C | 1.0 |
| Solver | lbfgs |
| Maximum iterations | 5,000 |
| Random state | 42 |
| Class weighting | None |
| Training sample weights | Not supplied |

## 7. Decision rule

The classification decision rule applies class-specific multipliers to the raw model probabilities.

| Class | Multiplier |
|---|---:|
| Diabetes | 3.00 |
| Normal | 1.00 |
| Prediabetes | 1.75 |

The multipliers originate from the median/mode summary of five nested outer-fold threshold selections for the provisional unweighted Logistic Regression candidate.

The decision procedure:
1. Obtains raw class probabilities from the fitted pipeline.
2. Multiplies each class probability by its class-specific multiplier.
3. Renormalizes the adjusted scores within each observation.
4. Selects the class with the highest adjusted score.

**Important:** The adjusted scores are decision scores, not calibrated probability estimates. They must not be presented as calibrated probabilities.

The saved pipeline contains the preprocessing and classifier. The multiplier function is implemented separately in the Step27 training scripts. A standalone new-record inference utility is now available at `scripts\predict_new_records.py`. It loads the saved Step27 logistic-regression pipeline and metadata and passed the documented synthetic smoke tests. These tests establish technical operation for the tested cases only; they do not establish independent predictive performance, clinical validity, clinical utility, or deployment readiness.

## 8. Evaluation evidence

The final full-cohort fit is not an independent performance evaluation. Evaluation evidence comes from the previously conducted five-fold nested outer-fold assessment and subsequent robustness analyses.

The Step25 candidate comparison ranked unweighted Logistic Regression first on the primary unweighted Macro-F1 criterion.

### Pooled class-level results

| Class | Unweighted precision | Unweighted recall | Unweighted F1 | Survey-weighted F1 |
|---|---:|---:|---:|---:|
| Diabetes | 0.337 | 0.409 | 0.370 | 0.315 |
| Normal | 0.783 | 0.662 | 0.717 | 0.786 |
| Prediabetes | 0.408 | 0.476 | 0.440 | 0.384 |

These results show substantially stronger classification performance for the Normal class than for Diabetes and Prediabetes.

### Baseline comparison

The decision adjustment increased pooled Diabetes and Prediabetes F1 while reducing Normal F1.

| Class | Baseline unweighted F1 | Adjusted unweighted F1 |
|---|---:|---:|
| Diabetes | 0.167 | 0.370 |
| Normal | 0.745 | 0.717 |
| Prediabetes | 0.422 | 0.440 |

The adjustment therefore represents a class-performance trade-off, not a uniform improvement across all classes.

## 9. Robustness and stability

The five-fold evaluation produced the following fold-level Macro-F1 summaries for the selected unweighted Logistic Regression candidate:

| Metric | Mean | Standard deviation |
|---|---:|---:|
| Unweighted Macro-F1 | 0.506219 | 0.012072 |
| Survey-weighted Macro-F1 | 0.495059 | 0.043650 |

The survey-weighted result exhibited greater fold-to-fold variation.

Class-specific analyses also showed variation, particularly for Diabetes and Prediabetes. No single tested multiplier-offset combination maximized all class-level metrics under both weighted and unweighted evaluation.

The robustness analyses are sensitivity assessments around previously selected fold-specific multipliers. They are not independent external validation or a new unbiased model-selection exercise.

## 10. Limitations

1. The model was trained on a specific NHANES cohort and its performance may not generalize to other populations or settings.
2. The full-cohort fit is not an independent evaluation.
3. Diabetes and Prediabetes classification performance is weaker than Normal classification performance.
4. Class-specific performance varies across evaluation folds.
5. Survey-weighted and unweighted metrics differ, and weighted fold-level performance is more variable.
6. The multiplier-adjusted scores are not calibrated probability estimates.
7. Training sample weights were not supplied to the final Logistic Regression fit.
8. The current saved pipeline and the separate decision-rule function do not constitute a documented standalone inference interface.
9. Clinical validity, clinical utility, and deployment readiness have not been established.

## 11. Reproducibility and artifact inventory

The Step27 output directory contains:

- `final_logistic_regression_pipeline.joblib`
- `final_model_coefficients.csv`
- `final_model_feature_names.csv`
- `final_model_intercepts.csv`
- `final_model_metadata.json`
- `final_model_training_audit.json`

The recorded 25-row reload check reports matching original and reloaded pipeline probabilities and predictions.

The six artifact SHA-256 fingerprints were recorded during the read-only audit. These provide a current integrity baseline; they do not independently establish historical script provenance.

The exact script version used to generate the saved Step27 artifacts has not been established. The two currently identified Step27 scripts contain matching decision-multiplier functions, but their relationship to the saved artifact generation event remains unresolved.

## 12. Deployment status

**Status: Not established as ready for clinical or production deployment.**

The project has a saved full-cohort model pipeline and a separately implemented decision rule. However, this audit has not established a standalone workflow that accepts new records, validates their schema, applies the saved preprocessing and classifier, and then applies the multiplier-based decision rule.

Further work would be required before any operational use, including:
- A documented new-record input schema.
- A reproducible inference implementation that loads the saved pipeline.
- Integration of the class-specific decision rule.
- Input validation and handling of missing or unfamiliar categorical values.
- Independent validation on an appropriate external dataset.
- Probability calibration assessment if probability interpretation is intended.
- Formal model approval and governance documentation.


**Formal approval:** Not established. No clinical or production approval is claimed.
