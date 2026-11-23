
from pathlib import Path
import sys

import pandas as pd
from sklearn.metrics import log_loss


ROOT = Path(__file__).resolve().parents[1]

AUDIT_DIR = (
    ROOT
    / "data"
    / "model_outputs"
    / "step21_oof_diagnostic_audit"
)

PREDICTIONS_FILE = (
    AUDIT_DIR / "step21_normalised_oof_predictions.csv"
)

METRICS_FILE = (
    AUDIT_DIR / "step21_overall_metrics.csv"
)

OUTPUT_FILE = (
    AUDIT_DIR / "step21_overall_metrics_corrected.csv"
)

CLASS_ORDER = ["Normal", "Prediabetes", "Diabetes"]

# sklearn's required lexicographical order.
SKLEARN_CLASS_ORDER = sorted(CLASS_ORDER)


def main():
    print("\nSTEP 21A: LOG-LOSS CORRECTION")
    print("=" * 55)

    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(PREDICTIONS_FILE)

    if not METRICS_FILE.exists():
        raise FileNotFoundError(METRICS_FILE)

    predictions = pd.read_csv(PREDICTIONS_FILE)
    metrics = pd.read_csv(METRICS_FILE)

    probability_columns = [
        f"Probability_{class_name}"
        for class_name in SKLEARN_CLASS_ORDER
    ]

    required = [
        "Model",
        "Training_Type",
        "Actual",
        "Survey_Weight",
    ] + probability_columns

    missing = [
        column for column in required
        if column not in predictions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing prediction columns: {missing}"
        )

    corrected_rows = []

    for _, metric_row in metrics.iterrows():

        model_name = metric_row["Model"]
        training_type = metric_row["Training_Type"]

        subset = predictions.loc[
            (predictions["Model"] == model_name)
            & (
                predictions["Training_Type"]
                == training_type
            )
        ].copy()

        if subset.empty:
            raise ValueError(
                f"No predictions for {model_name}/{training_type}"
            )

        actual = subset["Actual"].to_numpy()

        probabilities = subset[
            probability_columns
        ].to_numpy(dtype=float)

        weights = subset[
            "Survey_Weight"
        ].to_numpy(dtype=float)

        if not (weights > 0).all():
            raise ValueError(
                f"Non-positive weights for "
                f"{model_name}/{training_type}"
            )

        if not (
            probabilities >= 0
        ).all() or not (
            probabilities <= 1
        ).all():
            raise ValueError(
                f"Invalid probabilities for "
                f"{model_name}/{training_type}"
            )

        if not (
            abs(probabilities.sum(axis=1) - 1)
            <= 1e-5
        ).all():
            raise ValueError(
                f"Probability rows do not sum to 1 for "
                f"{model_name}/{training_type}"
            )

        if not set(actual).issubset(CLASS_ORDER):
            raise ValueError(
                f"Unexpected actual labels for "
                f"{model_name}/{training_type}"
            )

        unweighted_log_loss = log_loss(
            actual,
            probabilities,
            labels=SKLEARN_CLASS_ORDER,
        )

        weighted_log_loss = log_loss(
            actual,
            probabilities,
            labels=SKLEARN_CLASS_ORDER,
            sample_weight=weights,
        )

        row = metric_row.to_dict()

        row["Unweighted_Log_Loss"] = (
            unweighted_log_loss
        )

        row["Survey_Weighted_Log_Loss"] = (
            weighted_log_loss
        )

        corrected_rows.append(row)

        print(
            f"{model_name} | {training_type} | "
            f"Unweighted log loss: "
            f"{unweighted_log_loss:.6f} | "
            f"Survey-weighted log loss: "
            f"{weighted_log_loss:.6f}"
        )

    corrected_metrics = pd.DataFrame(corrected_rows)

    corrected_metrics.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nCORRECTED OVERALL METRICS")
    print("-" * 55)

    print(
        corrected_metrics[
            [
                "Model",
                "Training_Type",
                "Unweighted_Log_Loss",
                "Survey_Weighted_Log_Loss",
            ]
        ].to_string(index=False)
    )

    print("\nSTEP 21A COMPLETED")
    print("No models were fitted or refitted.")
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nSTEP 21A FAILED")
        print(f"{type(error).__name__}: {error}")
        sys.exit(1)
