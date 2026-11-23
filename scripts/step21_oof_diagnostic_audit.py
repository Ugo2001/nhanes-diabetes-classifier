
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss


# ============================================================
# STEP 21: OUT-OF-FOLD DIAGNOSTIC AUDIT
# No model fitting or refitting is performed.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "model_outputs"
AUDIT_DIR = OUTPUT_DIR / "step21_oof_diagnostic_audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_ORDER = ["Normal", "Prediabetes", "Diabetes"]
MODEL_ORDER = [
    "Logistic_Regression",
    "Random_Forest",
    "Hist_Gradient_Boosting",
]
TRAINING_ORDER = ["Weighted", "Unweighted"]

PROBABILITY_COLUMNS = {
    "Normal": "Probability_Normal",
    "Prediabetes": "Probability_Prediabetes",
    "Diabetes": "Probability_Diabetes",
}

SOURCE_FILES = {
    "Logistic_Regression": (
        OUTPUT_DIR
        / "logistic_regression_baseline"
        / "logistic_oof_predictions.csv"
    ),
    "Random_Forest": (
        OUTPUT_DIR
        / "random_forest_baseline"
        / "random_forest_oof_predictions.csv"
    ),
    "Hist_Gradient_Boosting": (
        OUTPUT_DIR
        / "hist_gradient_boosting_baseline"
        / "hist_gradient_boosting_oof_predictions.csv"
    ),
}


def fail(message):
    raise ValueError(message)


def validate_probability_columns(df, columns, source_name):
    missing = [column for column in columns if column not in df.columns]
    if missing:
        fail(f"{source_name}: missing probability columns: {missing}")

    values = df[columns].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        fail(f"{source_name}: non-finite probability values found.")

    if ((values < -1e-8) | (values > 1 + 1e-8)).any():
        fail(f"{source_name}: probabilities outside [0, 1] found.")

    row_sums = values.sum(axis=1)

    if not np.allclose(row_sums, 1.0, atol=1e-5):
        fail(
            f"{source_name}: probability rows do not sum to 1. "
            f"Maximum absolute deviation: "
            f"{np.max(np.abs(row_sums - 1.0)):.8f}"
        )


def make_standard_frame(
    df,
    model_name,
    training_type,
    prediction_column,
    probability_mapping,
):
    result = pd.DataFrame({
        "SEQN": df["SEQN"],
        "Fold": df["Fold"],
        "Model": model_name,
        "Training_Type": training_type,
        "Actual": df["Actual"],
        "Predicted": df[prediction_column],
        "Survey_Weight": df["Survey_Weight"],
    })

    for class_name in CLASS_ORDER:
        source_column = probability_mapping[class_name]
        result[f"Probability_{class_name}"] = df[source_column]

    return result


def load_logistic_or_rf(path, model_name):
    df = pd.read_csv(path)

    required = [
        "SEQN",
        "Fold",
        "Actual",
        "Survey_Weight",
        "Weighted_Prediction",
        "Unweighted_Prediction",
        "Weighted_Probability_Diabetes",
        "Unweighted_Probability_Diabetes",
        "Weighted_Probability_Normal",
        "Unweighted_Probability_Normal",
        "Weighted_Probability_Prediabetes",
        "Unweighted_Probability_Prediabetes",
    ]

    missing = [column for column in required if column not in df.columns]
    if missing:
        fail(f"{model_name}: missing required columns: {missing}")

    probability_columns = [
        f"{training}_{class_name}"
        for training in TRAINING_ORDER
        for class_name in [
            "Probability_Diabetes",
            "Probability_Normal",
            "Probability_Prediabetes",
        ]
    ]

    numeric_columns = ["SEQN", "Fold", "Survey_Weight"] + probability_columns

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df[numeric_columns].isna().any().any():
        fail(f"{model_name}: missing or non-numeric values found.")

    if df["SEQN"].duplicated().any():
        fail(f"{model_name}: duplicate participant IDs found.")

    if not set(df["Actual"].unique()).issubset(CLASS_ORDER):
        fail(f"{model_name}: unexpected actual class labels found.")

    frames = []

    for training_type in TRAINING_ORDER:
        mapping = {
            class_name: f"{training_type}_Probability_{class_name}"
            for class_name in CLASS_ORDER
        }

        prediction_column = f"{training_type}_Prediction"

        validate_probability_columns(
            df,
            list(mapping.values()),
            f"{model_name} {training_type}",
        )

        frames.append(
            make_standard_frame(
                df,
                model_name,
                training_type,
                prediction_column,
                mapping,
            )
        )

    return pd.concat(frames, ignore_index=True)


def load_hist_gradient_boosting(path):
    df = pd.read_csv(path)

    required = [
        "SEQN",
        "Fold",
        "Model",
        "Actual",
        "Predicted",
        "Survey_Weight",
        "Probability_Normal",
        "Probability_Prediabetes",
        "Probability_Diabetes",
    ]

    missing = [column for column in required if column not in df.columns]
    if missing:
        fail(
            "Hist_Gradient_Boosting: "
            f"missing required columns: {missing}"
        )

    df["SEQN"] = pd.to_numeric(df["SEQN"], errors="coerce")
    df["Fold"] = pd.to_numeric(df["Fold"], errors="coerce")
    df["Survey_Weight"] = pd.to_numeric(
        df["Survey_Weight"], errors="coerce"
    )

    for column in PROBABILITY_COLUMNS.values():
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df.isna().any().any():
        fail("Hist_Gradient_Boosting: missing or invalid values found.")

    observed_models = set(df["Model"].astype(str).unique())
    expected_models = set(TRAINING_ORDER)

    if observed_models != expected_models:
        fail(
            "Hist_Gradient_Boosting: unexpected Model values. "
            f"Expected {sorted(expected_models)}, "
            f"observed {sorted(observed_models)}."
        )

    if not set(df["Actual"].unique()).issubset(CLASS_ORDER):
        fail("Hist_Gradient_Boosting: unexpected actual class labels.")

    frames = []

    for training_type in TRAINING_ORDER:
        subset = df.loc[df["Model"] == training_type].copy()

        if subset["SEQN"].duplicated().any():
            fail(
                "Hist_Gradient_Boosting: duplicate participant IDs "
                f"for {training_type}."
            )

        validate_probability_columns(
            subset,
            list(PROBABILITY_COLUMNS.values()),
            f"Hist_Gradient_Boosting {training_type}",
        )

        frames.append(
            make_standard_frame(
                subset,
                "Hist_Gradient_Boosting",
                training_type,
                "Predicted",
                PROBABILITY_COLUMNS,
            )
        )

    return pd.concat(frames, ignore_index=True)


def validate_standard_data(data):
    required = [
        "SEQN",
        "Fold",
        "Model",
        "Training_Type",
        "Actual",
        "Predicted",
        "Survey_Weight",
        "Probability_Normal",
        "Probability_Prediabetes",
        "Probability_Diabetes",
    ]

    if data[required].isna().any().any():
        fail("Normalised data contains missing values.")

    if not set(data["Actual"].unique()).issubset(CLASS_ORDER):
        fail("Unexpected actual class labels in normalised data.")

    if not set(data["Predicted"].unique()).issubset(CLASS_ORDER):
        fail("Unexpected predicted class labels in normalised data.")

    if (data["Survey_Weight"] <= 0).any():
        fail("Non-positive survey weights found.")

    if (data["Fold"] < 1).any():
        fail("Invalid fold numbers found.")

    probability_columns = [
        "Probability_Normal",
        "Probability_Prediabetes",
        "Probability_Diabetes",
    ]

    values = data[probability_columns].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        fail("Non-finite probabilities found in normalised data.")

    if ((values < -1e-8) | (values > 1 + 1e-8)).any():
        fail("Probability outside [0, 1] found.")

    if not np.allclose(values.sum(axis=1), 1.0, atol=1e-5):
        fail("Probability rows do not sum to 1.")

    duplicate_keys = data.duplicated(
        subset=["SEQN", "Model", "Training_Type"]
    )

    if duplicate_keys.any():
        fail("Duplicate SEQN/model/training combinations found.")


def compare_source_consistency(data):
    reference = (
        data.loc[
            (data["Model"] == MODEL_ORDER[0])
            & (data["Training_Type"] == "Weighted"),
            ["SEQN", "Fold", "Actual", "Survey_Weight"],
        ]
        .sort_values("SEQN")
        .reset_index(drop=True)
    )

    if reference.empty:
        fail("No reference records available.")

    for model_name in MODEL_ORDER:
        for training_type in TRAINING_ORDER:
            subset = (
                data.loc[
                    (data["Model"] == model_name)
                    & (data["Training_Type"] == training_type),
                    ["SEQN", "Fold", "Actual", "Survey_Weight"],
                ]
                .sort_values("SEQN")
                .reset_index(drop=True)
            )

            if len(subset) != len(reference):
                fail(
                    f"{model_name}/{training_type}: "
                    "participant count differs from reference."
                )

            if not np.array_equal(
                subset["SEQN"].to_numpy(),
                reference["SEQN"].to_numpy(),
            ):
                fail(
                    f"{model_name}/{training_type}: "
                    "participant IDs differ from reference."
                )

            if not np.array_equal(
                subset["Fold"].to_numpy(),
                reference["Fold"].to_numpy(),
            ):
                fail(
                    f"{model_name}/{training_type}: "
                    "fold assignments differ from reference."
                )

            if not np.array_equal(
                subset["Actual"].to_numpy(),
                reference["Actual"].to_numpy(),
            ):
                fail(
                    f"{model_name}/{training_type}: "
                    "actual target labels differ from reference."
                )

            if not np.allclose(
                subset["Survey_Weight"].to_numpy(dtype=float),
                reference["Survey_Weight"].to_numpy(dtype=float),
                rtol=1e-10,
                atol=1e-8,
            ):
                fail(
                    f"{model_name}/{training_type}: "
                    "survey weights differ from reference."
                )

    return reference


def calculate_metrics(data):
    rows = []

    for (model_name, training_type), group in data.groupby(
        ["Model", "Training_Type"],
        sort=False,
    ):
        actual = group["Actual"].to_numpy()
        predicted = group["Predicted"].to_numpy()
        weights = group["Survey_Weight"].to_numpy(dtype=float)

        probability_columns = [
            f"Probability_{class_name}" for class_name in CLASS_ORDER
        ]

        probabilities = group[probability_columns].to_numpy(dtype=float)

        y_onehot = np.column_stack([
            (actual == class_name).astype(float)
            for class_name in CLASS_ORDER
        ])

        correct = actual == predicted

        class_recalls = []
        class_precisions = []
        class_f1s = []

        for class_name in CLASS_ORDER:
            actual_positive = actual == class_name
            predicted_positive = predicted == class_name

            tp = np.sum(actual_positive & predicted_positive)
            fp = np.sum(~actual_positive & predicted_positive)
            fn = np.sum(actual_positive & ~predicted_positive)

            recall = tp / (tp + fn) if (tp + fn) else np.nan
            precision = tp / (tp + fp) if (tp + fp) else np.nan

            if (
                np.isfinite(precision)
                and np.isfinite(recall)
                and (precision + recall) > 0
            ):
                f1 = 2 * precision * recall / (precision + recall)
            else:
                f1 = 0.0

            class_recalls.append(recall)
            class_precisions.append(precision)
            class_f1s.append(f1)

        brier_per_participant = np.sum(
            (probabilities - y_onehot) ** 2,
            axis=1,
        )

        rows.append({
            "Model": model_name,
            "Training_Type": training_type,
            "N": len(group),
            "Unweighted_Accuracy": np.mean(correct),
            "Survey_Weighted_Accuracy": np.average(
                correct.astype(float), weights=weights
            ),
            "Unweighted_Balanced_Accuracy": np.nanmean(class_recalls),
            "Survey_Weighted_Balanced_Accuracy": np.average(
                [
                    np.average(
                        (actual == class_name)
                        & (predicted == class_name),
                        weights=weights,
                    )
                    / np.average(actual == class_name, weights=weights)
                    if np.any(actual == class_name)
                    else np.nan
                    for class_name in CLASS_ORDER
                ]
            ),
            "Macro_Precision": np.nanmean(class_precisions),
            "Macro_Recall": np.nanmean(class_recalls),
            "Macro_F1": np.mean(class_f1s),
            "Unweighted_Multiclass_Brier": np.mean(
                brier_per_participant
            ),
            "Survey_Weighted_Multiclass_Brier": np.average(
                brier_per_participant, weights=weights
            ),
            "Unweighted_Log_Loss": log_loss(
                actual,
                probabilities,
                labels=CLASS_ORDER,
            ),
            "Survey_Weighted_Log_Loss": log_loss(
                actual,
                probabilities,
                labels=CLASS_ORDER,
                sample_weight=weights,
            ),
        })

    return pd.DataFrame(rows)


def create_class_metrics(data):
    rows = []

    for (model_name, training_type), group in data.groupby(
        ["Model", "Training_Type"],
        sort=False,
    ):
        weights = group["Survey_Weight"].to_numpy(dtype=float)

        for class_name in CLASS_ORDER:
            actual_positive = (
                group["Actual"].to_numpy() == class_name
            )
            predicted_positive = (
                group["Predicted"].to_numpy() == class_name
            )

            tp = actual_positive & predicted_positive
            fp = ~actual_positive & predicted_positive
            fn = actual_positive & ~predicted_positive

            recall = tp.sum() / actual_positive.sum()
            precision = (
                tp.sum() / predicted_positive.sum()
                if predicted_positive.sum()
                else np.nan
            )

            f1 = (
                2 * precision * recall / (precision + recall)
                if np.isfinite(precision)
                and np.isfinite(recall)
                and precision + recall > 0
                else 0.0
            )

            weighted_actual = np.average(
                actual_positive.astype(float), weights=weights
            )
            weighted_tp = np.average(
                tp.astype(float), weights=weights
            )
            weighted_predicted = np.average(
                predicted_positive.astype(float), weights=weights
            )

            weighted_recall = (
                weighted_tp / weighted_actual
                if weighted_actual > 0
                else np.nan
            )
            weighted_precision = (
                weighted_tp / weighted_predicted
                if weighted_predicted > 0
                else np.nan
            )

            weighted_f1 = (
                2 * weighted_precision * weighted_recall
                / (weighted_precision + weighted_recall)
                if np.isfinite(weighted_precision)
                and np.isfinite(weighted_recall)
                and weighted_precision + weighted_recall > 0
                else 0.0
            )

            rows.append({
                "Model": model_name,
                "Training_Type": training_type,
                "Class": class_name,
                "Actual_Count": int(actual_positive.sum()),
                "Predicted_Count": int(predicted_positive.sum()),
                "True_Positive": int(tp.sum()),
                "False_Positive": int(fp.sum()),
                "False_Negative": int(fn.sum()),
                "Unweighted_Precision": precision,
                "Unweighted_Recall": recall,
                "Unweighted_F1": f1,
                "Survey_Weighted_Precision": weighted_precision,
                "Survey_Weighted_Recall": weighted_recall,
                "Survey_Weighted_F1": weighted_f1,
                "Mean_Predicted_Probability": group[
                    f"Probability_{class_name}"
                ].mean(),
                "Survey_Weighted_Mean_Predicted_Probability": np.average(
                    group[f"Probability_{class_name}"],
                    weights=weights,
                ),
            })

    return pd.DataFrame(rows)


def create_confusion_routes(data):
    result = (
        data.groupby(
            ["Model", "Training_Type", "Actual", "Predicted"],
            observed=True,
        )
        .size()
        .reset_index(name="Participant_Count")
    )

    return result


def create_probability_distributions(data):
    rows = []

    for (model_name, training_type, actual_class), group in data.groupby(
        ["Model", "Training_Type", "Actual"],
        sort=False,
    ):
        weights = group["Survey_Weight"].to_numpy(dtype=float)

        for probability_class in CLASS_ORDER:
            column = f"Probability_{probability_class}"
            values = group[column].to_numpy(dtype=float)

            rows.append({
                "Model": model_name,
                "Training_Type": training_type,
                "Actual_Class": actual_class,
                "Probability_Class": probability_class,
                "N": len(group),
                "Mean_Probability": values.mean(),
                "Median_Probability": np.median(values),
                "SD_Probability": values.std(ddof=1),
                "Minimum_Probability": values.min(),
                "Maximum_Probability": values.max(),
                "Survey_Weighted_Mean_Probability": np.average(
                    values, weights=weights
                ),
            })

    return pd.DataFrame(rows)


def create_calibration_table(data):
    rows = []
    bin_edges = np.linspace(0.0, 1.0, 11)

    for (model_name, training_type), group in data.groupby(
        ["Model", "Training_Type"],
        sort=False,
    ):
        weights = group["Survey_Weight"].to_numpy(dtype=float)

        for class_name in CLASS_ORDER:
            probability_column = f"Probability_{class_name}"
            probabilities = group[probability_column].to_numpy(dtype=float)
            observed = (
                group["Actual"].to_numpy() == class_name
            ).astype(float)

            bins = pd.cut(
                probabilities,
                bins=bin_edges,
                include_lowest=True,
                right=True,
            )

            for interval in bins.categories:
                mask = (bins == interval)

                if not mask.any():
                    continue

                rows.append({
                    "Model": model_name,
                    "Training_Type": training_type,
                    "Class": class_name,
                    "Probability_Bin": str(interval),
                    "N": int(mask.sum()),
                    "Mean_Predicted_Probability": probabilities[
                        mask
                    ].mean(),
                    "Observed_Class_Frequency": observed[mask].mean(),
                    "Survey_Weighted_Mean_Predicted_Probability": (
                        np.average(
                            probabilities[mask],
                            weights=weights[mask],
                        )
                    ),
                    "Survey_Weighted_Observed_Frequency": (
                        np.average(
                            observed[mask],
                            weights=weights[mask],
                        )
                    ),
                })

    return pd.DataFrame(rows)


def create_prediction_agreement(data, reference):
    wide = data.pivot(
        index="SEQN",
        columns=["Model", "Training_Type"],
        values="Predicted",
    )

    rows = []

    for training_type in TRAINING_ORDER:
        for i, model_a in enumerate(MODEL_ORDER):
            for model_b in MODEL_ORDER[i + 1:]:
                a = wide[(model_a, training_type)]
                b = wide[(model_b, training_type)]

                rows.append({
                    "Training_Type": training_type,
                    "Model_A": model_a,
                    "Model_B": model_b,
                    "N": len(wide),
                    "Prediction_Agreement_Count": int(
                        (a == b).sum()
                    ),
                    "Prediction_Disagreement_Count": int(
                        (a != b).sum()
                    ),
                    "Prediction_Agreement_Rate": float(
                        (a == b).mean()
                    ),
                })

    for model_name in MODEL_ORDER:
        weighted_predictions = wide[(model_name, "Weighted")]
        unweighted_predictions = wide[(model_name, "Unweighted")]

        rows.append({
            "Training_Type": "Within_Model_Comparison",
            "Model_A": f"{model_name}_Weighted",
            "Model_B": f"{model_name}_Unweighted",
            "N": len(wide),
            "Prediction_Agreement_Count": int(
                (
                    weighted_predictions == unweighted_predictions
                ).sum()
            ),
            "Prediction_Disagreement_Count": int(
                (
                    weighted_predictions != unweighted_predictions
                ).sum()
            ),
            "Prediction_Agreement_Rate": float(
                (
                    weighted_predictions == unweighted_predictions
                ).mean()
            ),
        })

    return pd.DataFrame(rows)


def main():
    print("\nSTEP 21: OUT-OF-FOLD DIAGNOSTIC AUDIT")
    print("=" * 60)

    standard_frames = []

    for model_name in ["Logistic_Regression", "Random_Forest"]:
        path = SOURCE_FILES[model_name]
        print(f"\nLoading {model_name}: {path}")

        if not path.exists():
            fail(f"Source file not found: {path}")

        standard_frames.append(
            load_logistic_or_rf(path, model_name)
        )

    path = SOURCE_FILES["Hist_Gradient_Boosting"]
    print(f"\nLoading Hist_Gradient_Boosting: {path}")

    if not path.exists():
        fail(f"Source file not found: {path}")

    standard_frames.append(load_hist_gradient_boosting(path))

    data = pd.concat(standard_frames, ignore_index=True)

    validate_standard_data(data)

    print("\nNORMALISED DATA")
    print("-" * 60)
    print(f"Rows: {len(data):,}")
    print(f"Unique participants: {data['SEQN'].nunique():,}")
    print(f"Models: {sorted(data['Model'].unique())}")
    print(f"Training types: {sorted(data['Training_Type'].unique())}")

    reference = compare_source_consistency(data)

    print("\nSOURCE CONSISTENCY CHECKS")
    print("-" * 60)
    print("Participant IDs: PASS")
    print("Fold assignments: PASS")
    print("Actual target labels: PASS")
    print("Survey weights: PASS")
    print("Probability validity: PASS")

    metrics = calculate_metrics(data)
    class_metrics = create_class_metrics(data)
    confusion_routes = create_confusion_routes(data)
    probability_distributions = create_probability_distributions(data)
    calibration = create_calibration_table(data)
    agreement = create_prediction_agreement(data, reference)

    outputs = {
        "step21_normalised_oof_predictions.csv": data,
        "step21_overall_metrics.csv": metrics,
        "step21_class_metrics.csv": class_metrics,
        "step21_confusion_routes.csv": confusion_routes,
        "step21_probability_distributions.csv": probability_distributions,
        "step21_calibration_bins.csv": calibration,
        "step21_prediction_agreement.csv": agreement,
    }

    for filename, frame in outputs.items():
        output_path = AUDIT_DIR / filename
        frame.to_csv(output_path, index=False)
        print(f"Saved: {output_path}")

    print("\nOVERALL METRICS")
    print("-" * 60)
    print(metrics.round(4).to_string(index=False))

    print("\nCLASS-SPECIFIC METRICS")
    print("-" * 60)
    print(class_metrics.round(4).to_string(index=False))

    print("\nPREDICTION AGREEMENT")
    print("-" * 60)
    print(agreement.round(4).to_string(index=False))

    print("\nSTEP 21 COMPLETED")
    print("No models were fitted or refitted.")
    print(f"Audit outputs: {AUDIT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nSTEP 21 FAILED")
        print(f"{type(error).__name__}: {error}")
        sys.exit(1)
