
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)

# ------------------------------------------------------------
# PATHS AND CONFIGURATION
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    ROOT / "data" / "model_outputs"
    / "step22_nested_threshold_evaluation"
)

OUTPUT_DIR = (
    ROOT / "data" / "model_outputs"
    / "step23_threshold_robustness"
)

INPUT_FILE = INPUT_DIR / "step22_outer_oof_predictions.csv"

MODEL = "Logistic_Regression"
TRAINING_TYPE = "Unweighted"

OFFSETS = [-0.50, -0.25, 0.00, 0.25, 0.50]
CLASSES = ["Normal", "Prediabetes", "Diabetes"]

# ------------------------------------------------------------
# LOAD AND VALIDATE DATA
# ------------------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "SEQN",
    "Fold",
    "Model",
    "Training_Type",
    "Actual",
    "Survey_Weight",
    "Baseline_Prediction",
    "Adjusted_Prediction",
    "Selected_Diabetes_Multiplier",
    "Selected_Prediabetes_Multiplier",
    "Raw_Probability_Diabetes",
    "Raw_Probability_Normal",
    "Raw_Probability_Prediabetes",
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

df = df[
    (df["Model"] == MODEL)
    & (df["Training_Type"] == TRAINING_TYPE)
].copy()

if len(df) == 0:
    raise ValueError("No matching Logistic Regression OOF records.")

if df["SEQN"].duplicated().any():
    raise ValueError("Duplicate participant IDs detected.")

if df["Fold"].nunique() != 5:
    raise ValueError("Expected exactly five outer folds.")

# Actual is a column containing class labels.
if df["Actual"].isna().any():
    raise ValueError("Unexpected missing target labels.")

if not set(df["Actual"].unique()).issubset(set(CLASSES)):
    raise ValueError("Unexpected target class detected.")

if (df["Survey_Weight"] <= 0).any():
    raise ValueError("Non-positive survey weights detected.")

probability_columns = [
    "Raw_Probability_Normal",
    "Raw_Probability_Prediabetes",
    "Raw_Probability_Diabetes",
]

probabilities = df[probability_columns].to_numpy()

if not np.isfinite(probabilities).all():
    raise ValueError("Non-finite probability values detected.")

if (probabilities < 0).any() or (probabilities > 1).any():
    raise ValueError("Probability outside [0, 1].")

if not np.allclose(
    probabilities.sum(axis=1), 1.0, atol=1e-6
):
    raise ValueError("Raw probabilities do not sum to one.")

# ------------------------------------------------------------
# VERIFY FOLD-SPECIFIC THRESHOLDS
# ------------------------------------------------------------

fold_thresholds = (
    df.groupby("Fold", as_index=False)
    .agg(
        Diabetes_Multiplier=(
            "Selected_Diabetes_Multiplier", "first"
        ),
        Prediabetes_Multiplier=(
            "Selected_Prediabetes_Multiplier", "first"
        ),
        Unique_Diabetes_Multipliers=(
            "Selected_Diabetes_Multiplier", "nunique"
        ),
        Unique_Prediabetes_Multipliers=(
            "Selected_Prediabetes_Multiplier", "nunique"
        ),
        Participants=("SEQN", "count"),
    )
)

if (fold_thresholds["Unique_Diabetes_Multipliers"] != 1).any():
    raise ValueError("Inconsistent Diabetes multiplier within a fold.")

if (fold_thresholds["Unique_Prediabetes_Multipliers"] != 1).any():
    raise ValueError("Inconsistent Prediabetes multiplier within a fold.")

fold_thresholds.to_csv(
    OUTPUT_DIR / "step23_verified_fold_thresholds.csv",
    index=False,
)

# ------------------------------------------------------------
# METRIC FUNCTION
# ------------------------------------------------------------

def calculate_metrics(actual, predicted, weights=None):
    return {
        "Accuracy": accuracy_score(
            actual, predicted, sample_weight=weights
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            actual, predicted, sample_weight=weights
        ),
        "Macro_F1": f1_score(
            actual,
            predicted,
            labels=CLASSES,
            average="macro",
            sample_weight=weights,
            zero_division=0,
        ),
    }

# ------------------------------------------------------------
# LOCAL MULTIPLIER SENSITIVITY
# ------------------------------------------------------------

pooled_records = []
fold_records = []

for diabetes_offset in OFFSETS:
    for prediabetes_offset in OFFSETS:

        scenario_parts = []

        for fold in sorted(df["Fold"].unique()):

            fold_data = df[df["Fold"] == fold].copy()

            selected_diabetes = float(
                fold_data["Selected_Diabetes_Multiplier"].iloc[0]
            )

            selected_prediabetes = float(
                fold_data["Selected_Prediabetes_Multiplier"].iloc[0]
            )

            diabetes_multiplier = (
                selected_diabetes + diabetes_offset
            )

            prediabetes_multiplier = (
                selected_prediabetes + prediabetes_offset
            )

            if diabetes_multiplier <= 0 or prediabetes_multiplier <= 0:
                raise ValueError("Multipliers must be positive.")

            score_normal = (
                fold_data["Raw_Probability_Normal"].to_numpy()
            )

            score_prediabetes = (
                fold_data["Raw_Probability_Prediabetes"].to_numpy()
                * prediabetes_multiplier
            )

            score_diabetes = (
                fold_data["Raw_Probability_Diabetes"].to_numpy()
                * diabetes_multiplier
            )

            scores = np.column_stack([
                score_normal,
                score_prediabetes,
                score_diabetes,
            ])

            predicted = np.array(CLASSES)[
                np.argmax(scores, axis=1)
            ]

            fold_data["Sensitivity_Prediction"] = predicted
            scenario_parts.append(fold_data)

            actual = fold_data["Actual"]
            weights = fold_data["Survey_Weight"]

            unweighted_metrics = calculate_metrics(
                actual, predicted
            )

            weighted_metrics = calculate_metrics(
                actual, predicted, weights
            )

            fold_records.append({
                "Diabetes_Offset": diabetes_offset,
                "Prediabetes_Offset": prediabetes_offset,
                "Outer_Fold": fold,
                "N": len(fold_data),
                "Diabetes_Multiplier": diabetes_multiplier,
                "Prediabetes_Multiplier": prediabetes_multiplier,
                "Unweighted_Accuracy": unweighted_metrics["Accuracy"],
                "Unweighted_Balanced_Accuracy": (
                    unweighted_metrics["Balanced_Accuracy"]
                ),
                "Unweighted_Macro_F1": unweighted_metrics["Macro_F1"],
                "Survey_Weighted_Accuracy": weighted_metrics["Accuracy"],
                "Survey_Weighted_Balanced_Accuracy": (
                    weighted_metrics["Balanced_Accuracy"]
                ),
                "Survey_Weighted_Macro_F1": weighted_metrics["Macro_F1"],
            })

        scenario = pd.concat(scenario_parts, ignore_index=True)

        actual = scenario["Actual"]
        predicted = scenario["Sensitivity_Prediction"]
        weights = scenario["Survey_Weight"]

        unweighted_metrics = calculate_metrics(actual, predicted)
        weighted_metrics = calculate_metrics(actual, predicted, weights)

        pooled_records.append({
            "Diabetes_Offset": diabetes_offset,
            "Prediabetes_Offset": prediabetes_offset,
            "N": len(scenario),
            "Unweighted_Accuracy": unweighted_metrics["Accuracy"],
            "Unweighted_Balanced_Accuracy": (
                unweighted_metrics["Balanced_Accuracy"]
            ),
            "Unweighted_Macro_F1": unweighted_metrics["Macro_F1"],
            "Survey_Weighted_Accuracy": weighted_metrics["Accuracy"],
            "Survey_Weighted_Balanced_Accuracy": (
                weighted_metrics["Balanced_Accuracy"]
            ),
            "Survey_Weighted_Macro_F1": weighted_metrics["Macro_F1"],
        })

# ------------------------------------------------------------
# SAVE RESULTS
# ------------------------------------------------------------

pooled = pd.DataFrame(pooled_records).sort_values(
    ["Diabetes_Offset", "Prediabetes_Offset"]
)

fold_results = pd.DataFrame(fold_records).sort_values(
    ["Diabetes_Offset", "Prediabetes_Offset", "Outer_Fold"]
)

pooled.to_csv(
    OUTPUT_DIR / "step23_pooled_sensitivity_metrics.csv",
    index=False,
)

fold_results.to_csv(
    OUTPUT_DIR / "step23_fold_sensitivity_metrics.csv",
    index=False,
)

# ------------------------------------------------------------
# ORIGINAL SELECTED SCENARIO
# ------------------------------------------------------------

original = pooled[
    (pooled["Diabetes_Offset"] == 0.0)
    & (pooled["Prediabetes_Offset"] == 0.0)
].copy()

if len(original) != 1:
    raise ValueError("Could not identify original threshold scenario.")

original_row = original.iloc[0]

# ------------------------------------------------------------
# COMPARISON WITH ORIGINAL
# ------------------------------------------------------------

comparison = pooled.copy()

metric_columns = [
    "Unweighted_Accuracy",
    "Unweighted_Balanced_Accuracy",
    "Unweighted_Macro_F1",
    "Survey_Weighted_Accuracy",
    "Survey_Weighted_Balanced_Accuracy",
    "Survey_Weighted_Macro_F1",
]

for column in metric_columns:
    comparison[f"{column}_Change_From_Original"] = (
        comparison[column] - original_row[column]
    )

comparison.to_csv(
    OUTPUT_DIR / "step23_comparison_with_original.csv",
    index=False,
)

# ------------------------------------------------------------
# FOLD STABILITY SUMMARY
# ------------------------------------------------------------

fold_summary = (
    fold_results.groupby(
        ["Diabetes_Offset", "Prediabetes_Offset"]
    )
    .agg(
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
    )
    .reset_index()
)

fold_summary.to_csv(
    OUTPUT_DIR / "step23_fold_stability_summary.csv",
    index=False,
)

# ------------------------------------------------------------
# AUDIT
# ------------------------------------------------------------

audit = {
    "step": "23_threshold_robustness",
    "model": MODEL,
    "training_type": TRAINING_TYPE,
    "participants": int(len(df)),
    "unique_participants": int(df["SEQN"].nunique()),
    "outer_folds": int(df["Fold"].nunique()),
    "scenarios": int(len(pooled)),
    "offsets": OFFSETS,
    "normal_multiplier": 1.0,
    "original_scenario": {
        "diabetes_offset": 0.0,
        "prediabetes_offset": 0.0,
        "unweighted_macro_f1": float(
            original_row["Unweighted_Macro_F1"]
        ),
        "survey_weighted_macro_f1": float(
            original_row["Survey_Weighted_Macro_F1"]
        ),
    },
    "probabilities_used": "Original raw OOF probabilities",
    "held_out_evaluation": True,
    "thresholds_selected_using_outer_test_outcomes": False,
    "interpretation": (
        "Local sensitivity analysis around fold-specific "
        "inner-selected multipliers. Not a new unbiased "
        "model-selection estimate."
    ),
}

with open(
    OUTPUT_DIR / "step23_run_audit.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(audit, file, indent=4)

# ------------------------------------------------------------
# CONSOLE SUMMARY
# ------------------------------------------------------------

print("\nSTEP 23 THRESHOLD ROBUSTNESS COMPLETED")
print("--------------------------------------")
print("Participants:", len(df))
print("Unique participants:", df["SEQN"].nunique())
print("Outer folds:", df["Fold"].nunique())
print("Sensitivity scenarios:", len(pooled))

print("\nVERIFIED FOLD THRESHOLDS")
print(fold_thresholds.to_string(index=False))

print("\nORIGINAL SELECTED SCENARIO")
print(original.to_string(index=False))

print("\nTOP 10 SCENARIOS — UNWEIGHTED MACRO-F1")
print(
    pooled.sort_values(
        "Unweighted_Macro_F1", ascending=False
    ).head(10).to_string(index=False)
)

print("\nTOP 10 SCENARIOS — SURVEY-WEIGHTED MACRO-F1")
print(
    pooled.sort_values(
        "Survey_Weighted_Macro_F1", ascending=False
    ).head(10).to_string(index=False)
)

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nAUDIT FILE:")
print(OUTPUT_DIR / "step23_run_audit.json")
