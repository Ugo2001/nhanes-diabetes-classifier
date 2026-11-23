
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "model_outputs"
    / "hist_gradient_boosting_baseline"
    / "hist_gradient_boosting_oof_predictions.csv"
)

OUTPUT_DIR = INPUT_FILE.parent

OUTPUT_OVERALL = (
    OUTPUT_DIR
    / "hist_gradient_boosting_overall_metrics_corrected.csv"
)

OUTPUT_CLASS = (
    OUTPUT_DIR
    / "hist_gradient_boosting_class_metrics_corrected.csv"
)

CLASS_ORDER = [
    "Normal",
    "Prediabetes",
    "Diabetes",
]

# sklearn log_loss requires labels and probability columns
# to follow the same lexicographical ordering.
LOG_LOSS_ORDER = sorted(CLASS_ORDER)


def calculate_metrics(
    y_true,
    y_pred,
    probabilities,
    probability_order,
    sample_weight=None,
):
    probability_positions = [
        probability_order.index(label)
        for label in LOG_LOSS_ORDER
    ]

    probabilities_for_log_loss = probabilities[
        :,
        probability_positions,
    ]

    return {
        "Accuracy": accuracy_score(
            y_true,
            y_pred,
            sample_weight=sample_weight,
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            y_true,
            y_pred,
            sample_weight=sample_weight,
        ),
        "Macro_Precision": precision_score(
            y_true,
            y_pred,
            labels=CLASS_ORDER,
            average="macro",
            zero_division=0,
            sample_weight=sample_weight,
        ),
        "Macro_Recall": recall_score(
            y_true,
            y_pred,
            labels=CLASS_ORDER,
            average="macro",
            zero_division=0,
            sample_weight=sample_weight,
        ),
        "Macro_F1": f1_score(
            y_true,
            y_pred,
            labels=CLASS_ORDER,
            average="macro",
            zero_division=0,
            sample_weight=sample_weight,
        ),
        "Log_Loss": log_loss(
            y_true,
            probabilities_for_log_loss,
            labels=LOG_LOSS_ORDER,
            sample_weight=sample_weight,
        ),
    }


print("=" * 70)
print("HIST GRADIENT BOOSTING METRIC CORRECTION")
print("=" * 70)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"OOF prediction file not found: {INPUT_FILE}"
    )

oof = pd.read_csv(INPUT_FILE)

required_columns = [
    "SEQN",
    "Model",
    "Actual",
    "Predicted",
    "Survey_Weight",
] + [
    f"Probability_{class_name}"
    for class_name in CLASS_ORDER
]

missing_columns = [
    column
    for column in required_columns
    if column not in oof.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if oof[required_columns].isna().any().any():
    raise ValueError("Missing values found in OOF predictions.")

if set(oof["Model"].unique()) != {
    "Weighted",
    "Unweighted",
}:
    raise ValueError("Unexpected model labels.")

if set(oof["Actual"].unique()) != set(CLASS_ORDER):
    raise ValueError("Unexpected actual target classes.")

if (oof["Survey_Weight"] <= 0).any():
    raise ValueError("Non-positive survey weights detected.")

probability_columns = [
    f"Probability_{class_name}"
    for class_name in CLASS_ORDER
]

probability_matrix = oof[
    probability_columns
].to_numpy(dtype=float)

if not np.isfinite(probability_matrix).all():
    raise ValueError("Non-finite probabilities detected.")

if (probability_matrix < 0).any():
    raise ValueError("Negative probabilities detected.")

if (probability_matrix > 1).any():
    raise ValueError("Probabilities greater than 1 detected.")

if not np.allclose(
    probability_matrix.sum(axis=1),
    1.0,
    atol=1e-6,
):
    raise ValueError("Probability rows do not sum to 1.")

overall_records = []
class_records = []

for model_name in ["Weighted", "Unweighted"]:

    model_data = (
        oof.loc[oof["Model"] == model_name]
        .sort_values("SEQN")
        .reset_index(drop=True)
    )

    if model_data["SEQN"].duplicated().any():
        raise ValueError(
            f"{model_name}: duplicate participant predictions."
        )

    if model_data["SEQN"].nunique() != 2254:
        raise ValueError(
            f"{model_name}: expected 2,254 unique participants."
        )

    y_true = model_data["Actual"]
    y_pred = model_data["Predicted"]

    probabilities = model_data[
        probability_columns
    ].to_numpy(dtype=float)

    evaluation_sets = [
        ("Unweighted", None),
        (
            "Survey_Weighted",
            model_data["Survey_Weight"].to_numpy(dtype=float),
        ),
    ]

    for evaluation_name, evaluation_weights in evaluation_sets:

        metrics = calculate_metrics(
            y_true,
            y_pred,
            probabilities,
            CLASS_ORDER,
            evaluation_weights,
        )

        overall_records.append({
            "Model": model_name,
            "Evaluation": evaluation_name,
            **metrics,
        })

        for class_name in CLASS_ORDER:

            class_records.append({
                "Model": model_name,
                "Evaluation": evaluation_name,
                "Class": class_name,
                "Precision": precision_score(
                    y_true,
                    y_pred,
                    labels=[class_name],
                    average="macro",
                    zero_division=0,
                    sample_weight=evaluation_weights,
                ),
                "Recall": recall_score(
                    y_true,
                    y_pred,
                    labels=[class_name],
                    average="macro",
                    zero_division=0,
                    sample_weight=evaluation_weights,
                ),
                "F1": f1_score(
                    y_true,
                    y_pred,
                    labels=[class_name],
                    average="macro",
                    zero_division=0,
                    sample_weight=evaluation_weights,
                ),
            })


overall_df = pd.DataFrame(overall_records)
class_df = pd.DataFrame(class_records)

overall_df.to_csv(OUTPUT_OVERALL, index=False)
class_df.to_csv(OUTPUT_CLASS, index=False)

print("\nLog-loss probability order:")
print(LOG_LOSS_ORDER)

print("\nCORRECTED OVERALL METRICS")
print(
    overall_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    )
)

print("\nCLASS-SPECIFIC METRICS")
print(
    class_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    )
)

print("\nOUTPUT FILES")
print(OUTPUT_OVERALL)
print(OUTPUT_CLASS)

print("\nSTATUS: METRICS RECALCULATED")
print("Model refitting: None")
print("OOF predictions reused: Yes")
print("Log-loss class ordering: Corrected")
