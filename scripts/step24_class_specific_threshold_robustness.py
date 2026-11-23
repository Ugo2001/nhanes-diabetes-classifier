
from pathlib import Path
import json
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support


# ============================================================
# STEP24: CLASS-SPECIFIC THRESHOLD ROBUSTNESS
# ============================================================

INPUT_FILE = Path(
    "data/model_outputs/step22_nested_threshold_evaluation/"
    "step22_outer_oof_predictions.csv"
)

OUTPUT_DIR = Path(
    "data/model_outputs/step24_class_specific_threshold_robustness"
)

MODEL_NAME = "Logistic_Regression"
TRAINING_TYPE = "Unweighted"

CLASSES = ["Normal", "Prediabetes", "Diabetes"]

OFFSETS = [-0.50, -0.25, 0.00, 0.25, 0.50]

EXPECTED_PARTICIPANTS = 2254
EXPECTED_FOLDS = [1, 2, 3, 4, 5]


def calculate_class_metrics(
    actual,
    predicted,
    weights,
    fold,
    decision_type,
    diabetes_offset=None,
    prediabetes_offset=None,
    diabetes_multiplier=None,
    prediabetes_multiplier=None,
):
    """Calculate class-specific unweighted and weighted metrics."""

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    weights = np.asarray(weights, dtype=float)

    precision_u, recall_u, f1_u, support_u = (
        precision_recall_fscore_support(
            actual,
            predicted,
            labels=CLASSES,
            average=None,
            zero_division=0,
        )
    )

    precision_w, recall_w, f1_w, support_w = (
        precision_recall_fscore_support(
            actual,
            predicted,
            labels=CLASSES,
            average=None,
            sample_weight=weights,
            zero_division=0,
        )
    )

    results = []

    for i, class_name in enumerate(CLASSES):
        results.append({
            "Outer_Fold": fold,
            "Decision_Type": decision_type,
            "Diabetes_Offset": diabetes_offset,
            "Prediabetes_Offset": prediabetes_offset,
            "Diabetes_Multiplier": diabetes_multiplier,
            "Prediabetes_Multiplier": prediabetes_multiplier,
            "Class": class_name,

            "Unweighted_Precision": precision_u[i],
            "Unweighted_Recall": recall_u[i],
            "Unweighted_F1": f1_u[i],
            "Unweighted_Support": int(support_u[i]),

            "Survey_Weighted_Precision": precision_w[i],
            "Survey_Weighted_Recall": recall_w[i],
            "Survey_Weighted_F1": f1_w[i],
            "Survey_Weighted_Support": support_w[i],
        })

    return results


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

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
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # --------------------------------------------------------
    # 1. Select the primary candidate
    # --------------------------------------------------------

    df = df[
        (df["Model"] == MODEL_NAME)
        & (df["Training_Type"] == TRAINING_TYPE)
    ].copy()

    if len(df) != EXPECTED_PARTICIPANTS:
        raise ValueError(
            f"Expected {EXPECTED_PARTICIPANTS} rows; "
            f"found {len(df)}."
        )

    if df["SEQN"].nunique() != EXPECTED_PARTICIPANTS:
        raise ValueError(
            "Participant IDs are not unique."
        )

    if sorted(df["Fold"].unique().tolist()) != EXPECTED_FOLDS:
        raise ValueError("Unexpected outer-fold structure.")

    if df[required_columns].isnull().any().any():
        raise ValueError(
            "Missing values found in required columns."
        )

    if not df["Actual"].isin(CLASSES).all():
        raise ValueError("Unexpected actual class labels.")

    if not df["Baseline_Prediction"].isin(CLASSES).all():
        raise ValueError("Unexpected baseline predictions.")

    if not df["Adjusted_Prediction"].isin(CLASSES).all():
        raise ValueError("Unexpected adjusted predictions.")

    if (df["Survey_Weight"] <= 0).any():
        raise ValueError("Non-positive survey weights detected.")

    probability_columns = [
        "Raw_Probability_Normal",
        "Raw_Probability_Prediabetes",
        "Raw_Probability_Diabetes",
    ]

    probabilities = df[probability_columns].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities detected.")

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities outside [0, 1].")

    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Raw class probabilities do not sum to one.")

    print("INPUT AUDIT PASSED")
    print("Participants:", df["SEQN"].nunique())
    print("Rows:", len(df))
    print("Folds:", sorted(df["Fold"].unique().tolist()))
    print("Model:", MODEL_NAME)
    print("Training:", TRAINING_TYPE)

    # --------------------------------------------------------
    # 2. Verify fold-specific selected multipliers
    # --------------------------------------------------------

    fold_thresholds = []

    for fold, group in df.groupby("Fold"):

        diabetes_values = (
            group["Selected_Diabetes_Multiplier"].unique()
        )

        prediabetes_values = (
            group["Selected_Prediabetes_Multiplier"].unique()
        )

        if len(diabetes_values) != 1:
            raise ValueError(
                f"Fold {fold}: inconsistent Diabetes multipliers."
            )

        if len(prediabetes_values) != 1:
            raise ValueError(
                f"Fold {fold}: inconsistent Prediabetes multipliers."
            )

        diabetes_multiplier = float(diabetes_values[0])
        prediabetes_multiplier = float(prediabetes_values[0])

        if diabetes_multiplier <= 0 or prediabetes_multiplier <= 0:
            raise ValueError("Non-positive multiplier detected.")

        fold_thresholds.append({
            "Fold": int(fold),
            "Diabetes_Multiplier": diabetes_multiplier,
            "Prediabetes_Multiplier": prediabetes_multiplier,
            "N": len(group),
        })

    threshold_df = pd.DataFrame(fold_thresholds)

    print("\nVERIFIED FOLD THRESHOLDS")
    print(threshold_df.to_string(index=False))

    # --------------------------------------------------------
    # 3. Reconstruct the original adjusted predictions
    # --------------------------------------------------------

    original_predictions = np.empty(len(df), dtype=object)

    class_to_index = {
        class_name: i
        for i, class_name in enumerate(CLASSES)
    }

    for fold, group in df.groupby("Fold"):

        positions = df.index.get_indexer(group.index)

        diabetes_multiplier = float(
            group["Selected_Diabetes_Multiplier"].iloc[0]
        )

        prediabetes_multiplier = float(
            group["Selected_Prediabetes_Multiplier"].iloc[0]
        )

        scores = np.column_stack([
            group["Raw_Probability_Normal"].to_numpy(),
            group["Raw_Probability_Prediabetes"].to_numpy()
            * prediabetes_multiplier,
            group["Raw_Probability_Diabetes"].to_numpy()
            * diabetes_multiplier,
        ])

        predictions = np.array(CLASSES)[np.argmax(scores, axis=1)]

        original_predictions[positions] = predictions

    original_match = np.array_equal(
        original_predictions,
        df["Adjusted_Prediction"].to_numpy()
    )

    if not original_match:
        mismatch_count = int(
            np.sum(
                original_predictions
                != df["Adjusted_Prediction"].to_numpy()
            )
        )

        raise ValueError(
            "Reconstructed zero-offset predictions do not match "
            f"Step22 adjusted predictions. Mismatches: {mismatch_count}"
        )

    print("\nZERO-OFFSET RECONSTRUCTION PASSED")

    # --------------------------------------------------------
    # 4. Calculate baseline class-specific metrics
    # --------------------------------------------------------

    fold_results = []
    pooled_results = []

    baseline_fold_rows = []

    for fold, group in df.groupby("Fold"):

        baseline_fold_rows.extend(
            calculate_class_metrics(
                actual=group["Actual"],
                predicted=group["Baseline_Prediction"],
                weights=group["Survey_Weight"],
                fold=int(fold),
                decision_type="Baseline",
            )
        )

    fold_results.extend(baseline_fold_rows)

    pooled_results.extend(
        calculate_class_metrics(
            actual=df["Actual"],
            predicted=df["Baseline_Prediction"],
            weights=df["Survey_Weight"],
            fold="Pooled",
            decision_type="Baseline",
        )
    )

    # --------------------------------------------------------
    # 5. Evaluate all 25 threshold scenarios
    # --------------------------------------------------------

    scenario_count = 0

    for diabetes_offset, prediabetes_offset in itertools.product(
        OFFSETS, OFFSETS
    ):

        scenario_count += 1

        scenario_predictions = np.empty(len(df), dtype=object)

        scenario_fold_rows = []

        for fold, group in df.groupby("Fold"):

            positions = df.index.get_indexer(group.index)

            base_diabetes = float(
                group["Selected_Diabetes_Multiplier"].iloc[0]
            )

            base_prediabetes = float(
                group["Selected_Prediabetes_Multiplier"].iloc[0]
            )

            diabetes_multiplier = (
                base_diabetes + diabetes_offset
            )

            prediabetes_multiplier = (
                base_prediabetes + prediabetes_offset
            )

            if diabetes_multiplier <= 0 or prediabetes_multiplier <= 0:
                raise ValueError(
                    "A threshold scenario generated a non-positive "
                    "multiplier."
                )

            scores = np.column_stack([
                group["Raw_Probability_Normal"].to_numpy(),

                group["Raw_Probability_Prediabetes"].to_numpy()
                * prediabetes_multiplier,

                group["Raw_Probability_Diabetes"].to_numpy()
                * diabetes_multiplier,
            ])

            predictions = np.array(CLASSES)[
                np.argmax(scores, axis=1)
            ]

            scenario_predictions[positions] = predictions

            scenario_fold_rows.extend(
                calculate_class_metrics(
                    actual=group["Actual"],
                    predicted=predictions,
                    weights=group["Survey_Weight"],
                    fold=int(fold),
                    decision_type="Adjusted",
                    diabetes_offset=diabetes_offset,
                    prediabetes_offset=prediabetes_offset,
                    diabetes_multiplier=diabetes_multiplier,
                    prediabetes_multiplier=prediabetes_multiplier,
                )
            )

        fold_results.extend(scenario_fold_rows)

        pooled_results.extend(
            calculate_class_metrics(
                actual=df["Actual"],
                predicted=scenario_predictions,
                weights=df["Survey_Weight"],
                fold="Pooled",
                decision_type="Adjusted",
                diabetes_offset=diabetes_offset,
                prediabetes_offset=prediabetes_offset,
            )
        )

    # --------------------------------------------------------
    # 6. Save outputs
    # --------------------------------------------------------

    fold_metrics = pd.DataFrame(fold_results)
    pooled_metrics = pd.DataFrame(pooled_results)

    fold_path = OUTPUT_DIR / (
        "step24_fold_class_specific_metrics.csv"
    )

    pooled_path = OUTPUT_DIR / (
        "step24_pooled_class_specific_metrics.csv"
    )

    thresholds_path = OUTPUT_DIR / (
        "step24_verified_fold_thresholds.csv"
    )

    fold_metrics.to_csv(fold_path, index=False)
    pooled_metrics.to_csv(pooled_path, index=False)
    threshold_df.to_csv(thresholds_path, index=False)

    audit = {
        "step": "Step24_class_specific_threshold_robustness",
        "model": MODEL_NAME,
        "training_type": TRAINING_TYPE,
        "participants": int(df["SEQN"].nunique()),
        "rows": int(len(df)),
        "folds": EXPECTED_FOLDS,
        "classes": CLASSES,
        "threshold_offsets": OFFSETS,
        "threshold_scenarios": scenario_count,
        "baseline_included": True,
        "fold_class_metric_rows": int(len(fold_metrics)),
        "pooled_class_metric_rows": int(len(pooled_metrics)),
        "zero_offset_reconstruction_passed": bool(original_match),
        "probability_validation_passed": True,
        "positive_weight_validation_passed": True,
        "outputs": [
            str(fold_path),
            str(pooled_path),
            str(thresholds_path),
        ],
    }

    audit_path = OUTPUT_DIR / "step24_run_audit.json"

    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=4)

    # --------------------------------------------------------
    # 7. Print completion summary
    # --------------------------------------------------------

    print("\nSTEP24 COMPLETED SUCCESSFULLY")

    print("Threshold scenarios:", scenario_count)
    print("Fold-level class metric rows:", len(fold_metrics))
    print("Pooled class metric rows:", len(pooled_metrics))

    print("\nOUTPUT DIRECTORY:")
    print(OUTPUT_DIR)

    print("\nFILES CREATED:")
    print(fold_path)
    print(pooled_path)
    print(thresholds_path)
    print(audit_path)

    print("\nZERO-OFFSET POOLED CLASS METRICS:")

    original_pooled = pooled_metrics[
        (pooled_metrics["Decision_Type"] == "Adjusted")
        & (pooled_metrics["Diabetes_Offset"] == 0.0)
        & (pooled_metrics["Prediabetes_Offset"] == 0.0)
    ]

    print(original_pooled.to_string(index=False))


if __name__ == "__main__":
    main()
