# Model-Selection Decision Record

**Record ID:** A1
**Project:** NHANES Diabetes Classification
**Record type:** Model-selection provenance and audit record
**Status:** Retrospective documentation; formal approval not verified
**Prepared:** 23 November 2026

## 1. Purpose

This record documents the available evidence connecting the Step25 model-selection evidence synthesis to the Logistic Regression model fitted in Step27.

It distinguishes the evidence-based candidate ranking from formal model-selection approval. It does not create or imply an approval that is absent from the inspected records.

## 2. Evidence reviewed

### Step25 — Model-Selection Evidence Synthesis

Source: `data/model_outputs/step25_model_selection_evidence/step25_run_audit.json`

Step25 records:

- Primary selection metric: `Unweighted_Macro_F1`
- Secondary metric: `Unweighted_Balanced_Accuracy`
- Model refitting performed: `false`
- Threshold tuning performed: `false`
- Final model selected: `false`

Step25 describes its synthesis as descriptive and identifies limitations including the limited evidence from five outer folds and the absence of statistically significant model comparisons.

### Step27 — Final Logistic Regression Training Audit

Source: `data/model_outputs/step27_final_logistic_regression/final_model_training_audit.json`

Step27 records:

- Model: Logistic Regression
- Training type: Unweighted
- Participants fitted: 2,254
- Class counts:
  - Diabetes: 342
  - Normal: 1,219
  - Prediabetes: 693
- `final_model_selected_provisionally`: `true`
- Sample weights passed: `false`
- Independent evaluation performed: `false`

The recorded threshold multipliers are:

- Diabetes: 3.0
- Normal: 1.0
- Prediabetes: 1.75

## 3. Selection disposition established by the inspected evidence

The Step25 evidence synthesis ranks candidates using Unweighted Macro-F1 as its primary metric and Unweighted Balanced Accuracy as its secondary metric.

The previously inspected Step25 candidate comparison identifies Logistic Regression — Unweighted as the leading candidate under those criteria.

Step25 itself explicitly records that no final model was selected.

Step27 subsequently records a provisional Logistic Regression — Unweighted fit on the frozen 2,254-participant cohort.

The inspected records therefore establish consistency between the leading Step25 candidate and the model fitted in Step27. They do not establish a separate formal approval or an authorized final selection decision.

## 4. Approval and provenance status

**Formal model-selection approval: NOT VERIFIED.**

No separate approval or decision record was identified in the inspected project files.

The Step27 field `final_model_selected_provisionally: true` is evidence of a provisional status recorded by Step27. It is not, by itself, evidence of who authorized the selection, when authorization occurred, or what approval process was followed.

No approver, approval date, or authorization reference is asserted in this record.

## 5. Limitations

The following limitations remain applicable:

1. Step25 is a descriptive evidence synthesis and does not establish statistically significant differences between models.
2. Five outer folds provide limited evidence about generalisation.
3. The Step27 training audit records that independent evaluation was not performed.
4. The Step27 model fit must not be presented as an independently evaluated model.
5. The adjusted decision scores must not be described as calibrated probabilities.

## 6. Required follow-up

Before describing the model choice as formally approved:

1. Confirm whether an actual selection decision or authorization exists outside the inspected files.
2. If it exists, preserve its original date, decision-maker, and supporting evidence.
3. If it does not exist, obtain and document an explicit decision from the appropriate project authority.
4. Keep the distinction between provisional model fitting and formal approval visible in project documentation.

Any later approval must be recorded with its actual date and decision-maker. This retrospective record must not be silently backdated.

## 7. Preservation requirements

This documentation action does not authorize changes to:

- The frozen Step17 modeling cohort.
- Step22 nested threshold evaluation outputs.
- Step23 threshold robustness outputs.
- Step24 class-specific threshold robustness outputs.
- Step25 candidate rankings or evidence outputs.
- The existing Step27 fitted pipeline or its exported artifacts.
- Previously established research findings.

No model fitting, threshold tuning, or analysis rerun is performed by creating this record.

## 8. Audit conclusion

**A1 is closed as a documentation finding, not as proof of formal approval.**

The available evidence supports Logistic Regression — Unweighted as the leading Step25 candidate and confirms that Step27 fitted that candidate provisionally.

The formal authorization connecting the evidence synthesis to final model selection remains unverified.
