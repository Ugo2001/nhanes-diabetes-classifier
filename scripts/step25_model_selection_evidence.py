
from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# STEP25: MODEL-SELECTION EVIDENCE SYNTHESIS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = (
    ROOT / "data" / "model_outputs"
    / "step25_model_selection_evidence"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STEP22 = ROOT / "data" / "model_outputs" / "step22_nested_threshold_evaluation"
STEP23 = ROOT / "data" / "model_outputs" / "step23_threshold_robustness"
STEP24 = ROOT / "data" / "model_outputs" / "step24_class_specific_threshold_robustness"

FILES = {
    "overall": STEP22 / "step22_pooled_overall_metrics.csv",
    "class": STEP22 / "step22_pooled_class_metrics.csv",
    "fold": STEP22 / "step22_fold_metrics.csv",
    "thresholds": STEP22 / "step22_selected_thresholds.csv",
    "step23_stability": STEP23 / "step23_fold_stability_summary.csv",
    "step23_comparison": STEP23 / "step23_comparison_with_original.csv",
    "step24_class": STEP24 / "step24_pooled_class_specific_metrics.csv",
}

CLASSES = ["Normal", "Prediabetes", "Diabetes"]

EXPECTED_MODELS = [
    "Logistic_Regression",
    "Random_Forest",
    "HistGradientBoosting",
]

EXPECTED_TRAINING_TYPES = [
    "Unweighted",
    "Survey_Weighted",
]

EXPECTED_DECISIONS = [
    "Baseline",
    "Adjusted",
]


# ------------------------------------------------------------
# HELPER FUNCTIONS
# ------------------------------------------------------------

def stop(message):
    raise ValueError(message)


def load_csv(key):
    path = FILES[key]

    if not path.exists():
        stop(f"Required input file not found: {path}")

    df = pd.read_csv(path)

    if df.empty:
        stop(f"Input file is empty: {path}")

    print(f"Loaded {path.name}: {len(df)} rows")
    return df


def require_columns(df, columns, name):
    missing = [c for c in columns if c not in df.columns]

    if missing:
        stop(f"{name} is missing columns: {missing}")


def validate_numeric(df, columns, name, allow_missing=False):
    for column in columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

        if not allow_missing and df[column].isna().any():
            stop(
                f"{name}: invalid or missing numeric values "
                f"in {column}"
            )

        values = df[column].dropna()

        if not np.isfinite(values).all():
            stop(
                f"{name}: non-finite numeric values in {column}"
            )


def save(df, filename):
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=False)
    print(f"Saved: {path.name} ({len(df)} rows)")


# ------------------------------------------------------------
# 1. LOAD INPUTS
# ------------------------------------------------------------

overall = load_csv("overall")
class_metrics = load_csv("class")
fold_metrics = load_csv("fold")
thresholds = load_csv("thresholds")
step23_stability = load_csv("step23_stability")
step23_comparison = load_csv("step23_comparison")
step24_class = load_csv("step24_class")


# ------------------------------------------------------------
# NORMALIZE STEP22 DECISION LABELS
# ------------------------------------------------------------

for name, df in [
    ("Pooled overall metrics", overall),
    ("Pooled class metrics", class_metrics),
    ("Fold metrics", fold_metrics),
]:
    df["Decision_Type"] = df["Decision_Type"].replace({
        "Threshold_Adjusted": "Adjusted"
    })


# ------------------------------------------------------------
# 2. VALIDATE SCHEMAS
# ------------------------------------------------------------

require_columns(
    overall,
    [
        "Model", "Training_Type", "Decision_Type", "N",
        "Unweighted_Accuracy",
        "Unweighted_Balanced_Accuracy",
        "Unweighted_Macro_F1",
        "Unweighted_Log_Loss_Raw",
        "Unweighted_Brier_Raw",
        "Survey_Weighted_Accuracy",
        "Survey_Weighted_Balanced_Accuracy",
        "Survey_Weighted_Macro_F1",
        "Survey_Weighted_Log_Loss_Raw",
        "Survey_Weighted_Brier_Raw",
    ],
    "Pooled overall metrics",
)

require_columns(
    class_metrics,
    [
        "Model", "Training_Type", "Decision_Type",
        "Evaluation_Basis", "Class",
        "Precision", "Recall", "F1", "Support",
    ],
    "Pooled class metrics",
)

require_columns(
    fold_metrics,
    [
        "Outer_Fold", "Model", "Training_Type", "Decision_Type",
        "N",
        "Unweighted_Balanced_Accuracy",
        "Unweighted_Macro_F1",
        "Survey_Weighted_Balanced_Accuracy",
        "Survey_Weighted_Macro_F1",
    ],
    "Fold metrics",
)

require_columns(
    thresholds,
    [
        "Outer_Fold", "Model", "Training_Type",
        "Diabetes_Multiplier", "Prediabetes_Multiplier",
        "Inner_Macro_F1",
    ],
    "Selected thresholds",
)

require_columns(
    step23_stability,
    [
        "Diabetes_Offset", "Prediabetes_Offset",
        "Unweighted_Macro_F1_Mean",
        "Unweighted_Macro_F1_SD",
        "Unweighted_Macro_F1_Min",
        "Unweighted_Macro_F1_Max",
        "Survey_Weighted_Macro_F1_Mean",
        "Survey_Weighted_Macro_F1_SD",
        "Survey_Weighted_Macro_F1_Min",
        "Survey_Weighted_Macro_F1_Max",
    ],
    "Step23 fold stability",
)

require_columns(
    step23_comparison,
    [
        "Diabetes_Offset", "Prediabetes_Offset",
        "Unweighted_Macro_F1",
        "Survey_Weighted_Macro_F1",
        "Unweighted_Macro_F1_Change_From_Original",
        "Survey_Weighted_Macro_F1_Change_From_Original",
    ],
    "Step23 threshold comparison",
)

require_columns(
    step24_class,
    [
        "Decision_Type",
        "Diabetes_Offset", "Prediabetes_Offset",
        "Diabetes_Multiplier", "Prediabetes_Multiplier",
        "Class",
        "Unweighted_Precision", "Unweighted_Recall",
        "Unweighted_F1", "Unweighted_Support",
        "Survey_Weighted_Precision", "Survey_Weighted_Recall",
        "Survey_Weighted_F1", "Survey_Weighted_Support",
    ],
    "Step24 class-specific metrics",
)


# ------------------------------------------------------------
# 3. NUMERIC VALIDATION
# ------------------------------------------------------------

validate_numeric(
    overall,
    [
        "N",
        "Unweighted_Accuracy",
        "Unweighted_Balanced_Accuracy",
        "Unweighted_Macro_F1",
        "Unweighted_Log_Loss_Raw",
        "Unweighted_Brier_Raw",
        "Survey_Weighted_Accuracy",
        "Survey_Weighted_Balanced_Accuracy",
        "Survey_Weighted_Macro_F1",
        "Survey_Weighted_Log_Loss_Raw",
        "Survey_Weighted_Brier_Raw",
    ],
    "Pooled overall metrics",
)

validate_numeric(
    class_metrics,
    ["Precision", "Recall", "F1", "Support"],
    "Pooled class metrics",
)

validate_numeric(
    fold_metrics,
    [
        "Outer_Fold", "N",
        "Unweighted_Balanced_Accuracy",
        "Unweighted_Macro_F1",
        "Survey_Weighted_Balanced_Accuracy",
        "Survey_Weighted_Macro_F1",
    ],
    "Fold metrics",
)

validate_numeric(
    thresholds,
    [
        "Outer_Fold",
        "Diabetes_Multiplier",
        "Prediabetes_Multiplier",
        "Inner_Macro_F1",
    ],
    "Selected thresholds",
)

validate_numeric(
    step23_stability,
    [
        "Diabetes_Offset",
        "Prediabetes_Offset",
        "Unweighted_Macro_F1_Mean",
        "Unweighted_Macro_F1_SD",
        "Unweighted_Macro_F1_Min",
        "Unweighted_Macro_F1_Max",
        "Survey_Weighted_Macro_F1_Mean",
        "Survey_Weighted_Macro_F1_SD",
        "Survey_Weighted_Macro_F1_Min",
        "Survey_Weighted_Macro_F1_Max",
    ],
    "Step23 fold stability",
)

validate_numeric(
    step23_comparison,
    [
        "Diabetes_Offset",
        "Prediabetes_Offset",
        "Unweighted_Macro_F1",
        "Survey_Weighted_Macro_F1",
        "Unweighted_Macro_F1_Change_From_Original",
        "Survey_Weighted_Macro_F1_Change_From_Original",
    ],
    "Step23 threshold comparison",
)

# Step24 baseline rows may have undefined offsets.
# Missing offsets are allowed only for baseline rows.
validate_numeric(
    step24_class,
    [
        "Unweighted_Precision",
        "Unweighted_Recall",
        "Unweighted_F1",
        "Unweighted_Support",
        "Survey_Weighted_Precision",
        "Survey_Weighted_Recall",
        "Survey_Weighted_F1",
        "Survey_Weighted_Support",
    ],
    "Step24 class-specific metrics",
)

baseline_mask = step24_class["Decision_Type"].eq("Baseline")
alternative_mask = step24_class["Decision_Type"].eq("Adjusted")

if not baseline_mask.any():
    stop("Step24 has no Baseline rows.")

if not alternative_mask.any():
    stop("Step24 has no Adjusted rows.")

validate_numeric(
    step24_class.loc[baseline_mask],
    ["Diabetes_Offset", "Prediabetes_Offset"],
    "Step24 baseline offsets",
    allow_missing=True,
)

validate_numeric(
    step24_class.loc[alternative_mask],
    ["Diabetes_Offset", "Prediabetes_Offset"],
    "Step24 adjusted offsets",
)

if step24_class.loc[alternative_mask, [
    "Diabetes_Offset", "Prediabetes_Offset"
]].isna().any().any():
    stop("Step24 adjusted scenarios contain missing offsets.")


# ------------------------------------------------------------
# 4. STRUCTURAL VALIDATION
# ------------------------------------------------------------

if overall["N"].nunique() != 1:
    stop("Pooled overall results do not share a common N.")

if int(overall["N"].iloc[0]) != 2254:
    stop("Unexpected pooled participant count. Expected 2254.")

if set(overall["Model"]) != set(EXPECTED_MODELS):
    stop("Unexpected model names in pooled overall metrics.")

if set(overall["Training_Type"]) != set(EXPECTED_TRAINING_TYPES):
    stop("Unexpected training types in pooled overall metrics.")

if set(overall["Decision_Type"]) != set(EXPECTED_DECISIONS):
    stop("Unexpected decision types in pooled overall metrics.")

if set(class_metrics["Class"]) != set(CLASSES):
    stop("Class metrics do not contain exactly the expected classes.")

if set(fold_metrics["Outer_Fold"]) != {1, 2, 3, 4, 5}:
    stop("Fold metrics do not contain exactly five outer folds.")

if thresholds.duplicated(
    ["Outer_Fold", "Model", "Training_Type"]
).any():
    stop("Duplicate threshold selections found.")

if overall.duplicated(
    ["Model", "Training_Type", "Decision_Type"]
).any():
    stop("Duplicate pooled overall configurations found.")

if class_metrics.duplicated(
    [
        "Model", "Training_Type", "Decision_Type",
        "Evaluation_Basis", "Class",
    ]
).any():
    stop("Duplicate pooled class metric rows found.")

if set(step24_class["Class"]) != set(CLASSES):
    stop("Step24 does not contain exactly the three expected classes.")


# ------------------------------------------------------------
# 5. POOLED MODEL COMPARISON
# ------------------------------------------------------------

comparison = overall.copy()

comparison["Primary_Rank_Unweighted_Macro_F1"] = (
    comparison["Unweighted_Macro_F1"]
    .rank(method="min", ascending=False)
    .astype(int)
)

comparison["Supporting_Rank_Unweighted_BA"] = (
    comparison["Unweighted_Balanced_Accuracy"]
    .rank(method="min", ascending=False)
    .astype(int)
)

comparison["Supporting_Rank_Weighted_Macro_F1"] = (
    comparison["Survey_Weighted_Macro_F1"]
    .rank(method="min", ascending=False)
    .astype(int)
)

comparison["Supporting_Rank_Weighted_BA"] = (
    comparison["Survey_Weighted_Balanced_Accuracy"]
    .rank(method="min", ascending=False)
    .astype(int)
)

comparison["Probability_Quality_Rank_Unweighted"] = (
    comparison["Unweighted_Log_Loss_Raw"]
    .rank(method="min", ascending=True)
    .astype(int)
)

comparison["Probability_Quality_Rank_Weighted"] = (
    comparison["Survey_Weighted_Log_Loss_Raw"]
    .rank(method="min", ascending=True)
    .astype(int)
)

comparison = comparison.sort_values(
    [
        "Decision_Type",
        "Primary_Rank_Unweighted_Macro_F1",
        "Supporting_Rank_Unweighted_BA",
    ]
)

save(comparison, "step25_pooled_model_comparison.csv")


# ------------------------------------------------------------
# 6. CLASS-LEVEL PERFORMANCE
# ------------------------------------------------------------

class_comparison = class_metrics.sort_values(
    [
        "Decision_Type",
        "Evaluation_Basis",
        "Model",
        "Training_Type",
        "Class",
    ]
)

save(
    class_comparison,
    "step25_class_performance_comparison.csv"
)


# ------------------------------------------------------------
# 7. OUTER-FOLD PERFORMANCE STABILITY
# ------------------------------------------------------------

fold_summary = (
    fold_metrics
    .groupby(
        ["Model", "Training_Type", "Decision_Type"],
        as_index=False
    )
    .agg(
        Fold_Count=("Outer_Fold", "nunique"),
        Participants_Total=("N", "sum"),

        Unweighted_Macro_F1_Mean=(
            "Unweighted_Macro_F1", "mean"
        ),
        Unweighted_Macro_F1_SD=(
            "Unweighted_Macro_F1", "std"
        ),
        Unweighted_Macro_F1_Min=(
            "Unweighted_Macro_F1", "min"
        ),
        Unweighted_Macro_F1_Max=(
            "Unweighted_Macro_F1", "max"
        ),

        Unweighted_BA_Mean=(
            "Unweighted_Balanced_Accuracy", "mean"
        ),
        Unweighted_BA_SD=(
            "Unweighted_Balanced_Accuracy", "std"
        ),

        Survey_Weighted_Macro_F1_Mean=(
            "Survey_Weighted_Macro_F1", "mean"
        ),
        Survey_Weighted_Macro_F1_SD=(
            "Survey_Weighted_Macro_F1", "std"
        ),
        Survey_Weighted_Macro_F1_Min=(
            "Survey_Weighted_Macro_F1", "min"
        ),
        Survey_Weighted_Macro_F1_Max=(
            "Survey_Weighted_Macro_F1", "max"
        ),

        Survey_Weighted_BA_Mean=(
            "Survey_Weighted_Balanced_Accuracy", "mean"
        ),
        Survey_Weighted_BA_SD=(
            "Survey_Weighted_Balanced_Accuracy", "std"
        ),
    )
)

if not (fold_summary["Fold_Count"] == 5).all():
    stop("At least one configuration does not have five outer folds.")

save(fold_summary, "step25_fold_stability_summary.csv")


# ------------------------------------------------------------
# 8. POOLED CLASS METRICS
# ------------------------------------------------------------

# These remain pooled class metrics. They are not treated as
# fold-level class metrics because the source table is pooled.

save(
    class_comparison.copy(),
    "step25_pooled_class_metrics_for_review.csv"
)


# ------------------------------------------------------------
# 9. SELECTED THRESHOLD STABILITY
# ------------------------------------------------------------

threshold_summary = (
    thresholds
    .groupby(
        ["Model", "Training_Type"],
        as_index=False
    )
    .agg(
        Fold_Count=("Outer_Fold", "nunique"),

        Diabetes_Multiplier_Mean=(
            "Diabetes_Multiplier", "mean"
        ),
        Diabetes_Multiplier_SD=(
            "Diabetes_Multiplier", "std"
        ),
        Diabetes_Multiplier_Min=(
            "Diabetes_Multiplier", "min"
        ),
        Diabetes_Multiplier_Max=(
            "Diabetes_Multiplier", "max"
        ),

        Prediabetes_Multiplier_Mean=(
            "Prediabetes_Multiplier", "mean"
        ),
        Prediabetes_Multiplier_SD=(
            "Prediabetes_Multiplier", "std"
        ),
        Prediabetes_Multiplier_Min=(
            "Prediabetes_Multiplier", "min"
        ),
        Prediabetes_Multiplier_Max=(
            "Prediabetes_Multiplier", "max"
        ),

        Inner_Macro_F1_Mean=("Inner_Macro_F1", "mean"),
        Inner_Macro_F1_SD=("Inner_Macro_F1", "std"),
    )
)

if not (threshold_summary["Fold_Count"] == 5).all():
    stop("Threshold summary does not have five selections per configuration.")

save(
    threshold_summary,
    "step25_threshold_stability_summary.csv"
)


# ------------------------------------------------------------
# 10. STEP23 THRESHOLD SENSITIVITY
# ------------------------------------------------------------

step23_comparison = step23_comparison.sort_values(
    "Unweighted_Macro_F1",
    ascending=False
)

step23_stability = step23_stability.sort_values(
    "Unweighted_Macro_F1_Mean",
    ascending=False
)

save(
    step23_comparison,
    "step25_threshold_sensitivity_comparison.csv"
)

save(
    step23_stability,
    "step25_threshold_sensitivity_fold_stability.csv"
)


# ------------------------------------------------------------
# 11. STEP24 CLASS-SPECIFIC THRESHOLD TRADE-OFFS
# ------------------------------------------------------------

step24_class = step24_class.copy()

step24_class["Scenario"] = np.where(
    step24_class["Decision_Type"].eq("Baseline"),
    "Baseline",
    np.where(
        np.isclose(
            step24_class["Diabetes_Offset"].fillna(0), 0
        )
        & np.isclose(
            step24_class["Prediabetes_Offset"].fillna(0), 0
        ),
        "Original",
        "Alternative",
    ),
)

scenario_keys = [
    "Decision_Type",
    "Diabetes_Offset",
    "Prediabetes_Offset",
]

step24_class["Unweighted_Macro_F1_From_Class_F1"] = (
    step24_class
    .groupby(scenario_keys)["Unweighted_F1"]
    .transform("mean")
)

step24_class["Survey_Weighted_Macro_F1_From_Class_F1"] = (
    step24_class
    .groupby(scenario_keys)["Survey_Weighted_F1"]
    .transform("mean")
)

step24_class = step24_class.sort_values(
    [
        "Scenario",
        "Decision_Type",
        "Diabetes_Offset",
        "Prediabetes_Offset",
        "Class",
    ],
    na_position="first",
)

save(
    step24_class,
    "step25_class_specific_threshold_tradeoffs.csv"
)


# ------------------------------------------------------------
# 12. ADJUSTED CANDIDATE EVIDENCE
# ------------------------------------------------------------

adjusted = comparison[
    comparison["Decision_Type"] == "Adjusted"
].copy()

adjusted = adjusted.sort_values(
    [
        "Unweighted_Macro_F1",
        "Unweighted_Balanced_Accuracy",
    ],
    ascending=False,
).reset_index(drop=True)

adjusted["Primary_Candidate_Order"] = (
    np.arange(1, len(adjusted) + 1)
)

# Restrict fold summary to adjusted decisions before merging.
adjusted_fold_summary = fold_summary[
    fold_summary["Decision_Type"] == "Adjusted"
].copy()

candidate_columns = [
    "Primary_Candidate_Order",
    "Model",
    "Training_Type",
    "N",
    "Unweighted_Macro_F1",
    "Unweighted_Balanced_Accuracy",
    "Survey_Weighted_Macro_F1",
    "Survey_Weighted_Balanced_Accuracy",
    "Unweighted_Log_Loss_Raw",
    "Survey_Weighted_Log_Loss_Raw",
    "Unweighted_Brier_Raw",
    "Survey_Weighted_Brier_Raw",
]

candidate_evidence = adjusted[candidate_columns].merge(
    adjusted_fold_summary[
        [
            "Model",
            "Training_Type",
            "Unweighted_Macro_F1_Mean",
            "Unweighted_Macro_F1_SD",
            "Survey_Weighted_Macro_F1_Mean",
            "Survey_Weighted_Macro_F1_SD",
        ]
    ],
    on=["Model", "Training_Type"],
    how="left",
    validate="one_to_one",
)

if len(candidate_evidence) != 6:
    stop("Adjusted candidate evidence should contain exactly six configurations.")

save(
    candidate_evidence,
    "step25_adjusted_candidate_evidence.csv"
)


# ------------------------------------------------------------
# 13. RUN AUDIT
# ------------------------------------------------------------

audit = {
    "step": "Step25 Model-Selection Evidence Synthesis",
    "status": "completed",
    "participants": int(overall["N"].iloc[0]),
    "models": sorted(overall["Model"].unique().tolist()),
    "training_types": sorted(
        overall["Training_Type"].unique().tolist()
    ),
    "decision_types": sorted(
        overall["Decision_Type"].unique().tolist()
    ),
    "outer_folds": sorted(
        fold_metrics["Outer_Fold"].astype(int).unique().tolist()
    ),
    "classes": sorted(
        class_metrics["Class"].unique().tolist()
    ),
    "primary_selection_metric": "Unweighted_Macro_F1",
    "secondary_metric": "Unweighted_Balanced_Accuracy",
    "model_refitting_performed": False,
    "threshold_tuning_performed": False,
    "final_model_selected": False,
    "step24_baseline_missing_offsets_allowed": True,
    "adjusted_candidate_merge_validated_one_to_one": True,
    "limitations": [
        "Five outer folds provide limited evidence about generalisation.",
        "Fold metrics are not independent national survey estimates.",
        "Pooled class metrics do not provide class-specific fold variability.",
        "Complete-case results should not automatically be interpreted as nationally representative.",
        "The synthesis is descriptive and does not establish statistically significant differences between models.",
    ],
    "input_files": {
        key: str(path.relative_to(ROOT))
        for key, path in FILES.items()
    },
    "output_files": [
        "step25_pooled_model_comparison.csv",
        "step25_class_performance_comparison.csv",
        "step25_fold_stability_summary.csv",
        "step25_pooled_class_metrics_for_review.csv",
        "step25_threshold_stability_summary.csv",
        "step25_threshold_sensitivity_comparison.csv",
        "step25_threshold_sensitivity_fold_stability.csv",
        "step25_class_specific_threshold_tradeoffs.csv",
        "step25_adjusted_candidate_evidence.csv",
        "step25_run_audit.json",
    ],
}

with open(
    OUTPUT_DIR / "step25_run_audit.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(audit, file, indent=4)

print("\nSTEP25 COMPLETED SUCCESSFULLY")
print(f"Output directory: {OUTPUT_DIR}")
print(f"Participants: {audit['participants']}")
print(f"Models: {len(audit['models'])}")
print(f"Training configurations: {len(audit['training_types'])}")
print(f"Decision types: {len(audit['decision_types'])}")
print(f"Outer folds: {len(audit['outer_folds'])}")
print(f"Classes: {len(audit['classes'])}")
print("Model refitting: No")
print("Threshold tuning: No")
print("Final model selected: No")
