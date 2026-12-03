# NHANES Diabetes Classification Project — Closure Report

**Closure date:** 3 December 2026
**Project:** NHANES Diabetes Classification and Agreement Analysis
**Project directory:** `C:\Users\UGO\OneDrive\Documents\nhanes-diabetes-classifier`

## 1. Closure decision

The substantive research and implementation work for this project is considered complete. The project is closed for this phase, with reproducibility, provenance, validation, and repository-state limitations recorded below.

The project owner has confirmed that `scripts\step27_fit_final_logistic_regression.py` is the historical Step27 model-fitting script. The A4-safe variant, `scripts\step27_fit_final_logistic_regression_A4_safe.py`, is treated as a later, safeguard-focused successor candidate. It preserves the original model specification but did not pass its isolated artifact-validation run. It must therefore be described as experimental and not as a validated replacement.

This closure does **not** certify independent external validation, clinical validity, clinical utility, or production readiness.

## 2. Work completed

- Reconstructed NHANES analytical data and cohort preparation.
- Survey-weighted HbA1c and fasting plasma glucose classification-agreement analysis.
- Subgroup and sensitivity analyses, including the distinction between residual-degrees-of-freedom and full-design-degrees-of-freedom approaches.
- Logistic-regression model development, evaluation, and provisional model-selection documentation.
- Step27 full-cohort logistic-regression fit and saved model artifacts.
- Saved-pipeline reload and consistency checks.
- Standalone new-record prediction implementation and synthetic smoke tests.
- Streamlit application startup, health-endpoint, interface-rendering, and previously completed prediction-interaction checks.
- README, provisional model card, inference implementation audit, and prediction user guide.
- Raw-data integrity checks and frozen-cohort identity verification.
- Read-only review of relevant code changes, report content, and repository status.
- Isolated reproducibility testing of the historical Step27 script and isolated testing of the A4-safe successor candidate.

## 3. Key analytical and model facts

The final agreement-analysis cohort contained **2,292** positive-weight adult participants with complete HbA1c and fasting plasma glucose measurements. The BMI complete-case analysis contained **2,255** participants.

The survey design used 15 strata and 30 stratum–PSU combinations, giving 15 design degrees of freedom for the full-design approach.

The reported survey-weighted classification agreement was approximately **58.33%**. The weighted FPG-higher proportion was approximately **35.34%**, and the weighted HbA1c-higher proportion was approximately **6.33%**.

The final Step27 model was a logistic-regression pipeline fitted to **2,254** records in the frozen modeling cohort. It used six input predictors before categorical encoding and 16 encoded features. The model was fitted without sample weights. Class-specific decision multipliers were applied to scores; those adjusted scores are not calibrated probabilities.

These figures identify the project state; they do not replace the full statistical report.

## 4. Step27 historical script and successor candidate

### 4.1 Historical implementation

The project owner has confirmed that `scripts\step27_fit_final_logistic_regression.py` is the historical Step27 model-fitting script.

The working copy was modified relative to Git `HEAD`. The reviewed change was:

- Git `HEAD`: `PROJECT_ROOT = Path.cwd()`
- Working copy: `PROJECT_ROOT = Path(__file__).resolve().parent.parent`

The reviewed modification changes project-root resolution. It did not change the model parameters, predictors, class multipliers, weighting choices, or statistical specifications.

A file's current `LastWriteTime` reflects its latest save/modification and does not preserve the earlier timestamp. Therefore, the current timestamp alone cannot establish when the historical version was first created or executed.

### 4.2 Historical script reproducibility

The historical script was run in an isolated temporary project copy, using a copied frozen cohort and a separate output directory. It completed successfully and passed its saved-pipeline reload checks.

Compared with the historical project artifacts, the isolated run reproduced five of the six artifacts byte-for-byte. The metadata JSON differed only in its time-dependent training timestamp; its remaining content was reported as equivalent.

The frozen modeling cohort SHA-256 used in the test was:

`6345be3322582617a260c76fb8e0473bb25b090e5daca37d8e9244d965564635`

This supports reproducibility of the identified historical script against the current frozen cohort. It does not constitute recovery of a contemporaneous historical execution log.

### 4.3 A4-safe successor candidate

A4-safe was developed as a later, safeguard-focused successor candidate to the historical script. Its purpose was to retain the same statistical model specification while strengthening artifact staging, validation, reload checks, and publication safeguards.

The isolated comparison found that it retained the same:
- Frozen modeling cohort and sample size (2,254).
- Logistic-regression model and predictors.
- Solver (`lbfgs`), regularization (`C=1.0`), and maximum iterations (5,000).
- Unweighted fitting approach.
- Class multipliers (Diabetes 3.00, Normal 1.00, Prediabetes 1.75).
- Preprocessing and encoded feature configuration.

Its intended changes were operational safeguards, not a new statistical model.

**Isolated test result: failed before publication.** The script wrote the pipeline and four CSV artifacts to a staging directory, then called `validate_staged_artifacts()`. That validator attempted to read `final_model_metadata.json` and `final_model_training_audit.json` before the script had created those files. The JSON files were written later in the script. The resulting `FileNotFoundError` is therefore a validation-order defect.

The A4-safe staging directory contained the pipeline and four CSV artifacts but not the two JSON files. Publication did not complete. The test took place in an isolated temporary copy; the historical model artifacts and original project files were not overwritten.

A4-safe is retained as an **experimental successor candidate with a known validation defect**. It is not a validated operational replacement and was not repaired or rerun as part of this closure.

## 5. Application and inference implementation

The saved pipeline, metadata, and application input mappings were inspected for consistency. The app's six input fields and category codes aligned with the saved pipeline's numeric and categorical feature configuration.

The Streamlit app was started locally. Its health endpoint returned `ok`, and the user confirmed that the application title, research warning, input fields, and submit control rendered in the browser. Prediction interaction had already been tested in the earlier project workflow and was not repeated during the final audit.

The application and model remain research-oriented. They are not established as a medical device or diagnostic system.

## 6. Outstanding limitations

1. **Historical execution log:** The project owner has identified the historical script. A contemporaneous execution record from the original model-fitting date was not recovered during the audit.
2. **A4-safe successor:** It has a known validation-order defect and has not passed a complete isolated publication test. It must not be presented as a validated replacement.
3. **Report-generation provenance:** The replacement report script has a timestamp closely following the revised report's timestamp, and its source/output paths are consistent with the report files. This chronology does not prove that the script generated the revised report.
4. **Replacement report-generator validation gaps:** Three weaknesses remain identified:
   - It does not verify that the full-design-degrees-of-freedom primary Holm-significant associations match the expected set.
   - It does not verify that the full-design primary coefficient output contains all three expected primary models.
   - Its sensitivity odds-ratio checks do not explicitly reject positive infinity through a finite-value check.

   These are validation weaknesses. They do not, by themselves, establish that the report's statistical estimates are incorrect.
5. **Git working tree:** The recorded status included tracked modifications, a deleted tracked report-generation script, and untracked files. No claim is made that the changes were committed or that the repository is clean.
6. **Independent evaluation:** Independent external evaluation has not been established.
7. **Clinical validity and utility:** Clinical validity, clinical utility, and performance in independent populations, including Nigerian populations, have not been established by this project.

## 7. Model-use restrictions

The final logistic-regression model should be described as a **provisional research model**.

- Do not present its outputs as a clinical diagnosis.
- Do not describe adjusted scores as calibrated probabilities.
- Do not claim independent external validation, clinical validity, clinical utility, or production approval.
- Clinical assessment and appropriate laboratory testing remain necessary for real-world health decisions.

## 8. Scope and preservation record

The final audit and closure work did not authorize or perform:

- Retraining the model.
- Replacing the historical model artifacts.
- Altering the frozen analytical cohort.
- Repairing or rerunning the A4-safe Step27 script after its isolated failure.
- Executing the replacement statistical-report generator.
- Committing, resetting, or cleaning the Git working tree.
- Deleting temporary reproducibility files.

The isolated Step27 test copies remained separate from the main project directory. Temporary audit files were not deleted. The Streamlit server was still running under process ID `14892` at the last recorded check; this report does not assert its current status.

## 9. Final status

**Project phase status: CLOSED — substantive research and implementation work complete, with documented limitations.**

The historical Step27 implementation is identified as `step27_fit_final_logistic_regression.py`. A4-safe is preserved as an experimental successor candidate, pending correction and successful validation in a future phase if that successor is still desired.

No further development or audit activity is required to close this phase. Any future A4-safe repair, external validation, model redevelopment, deployment assessment, report-generator hardening, or additional analysis should be treated as a new phase.

---

*Prepared from the project work and audit findings recorded through 3 December 2026. This report documents the recorded project state; it does not independently re-execute analyses or verify the current filesystem after that date.*
