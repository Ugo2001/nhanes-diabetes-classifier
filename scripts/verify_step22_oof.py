from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path("data/model_outputs/step22_nested_threshold_evaluation")

OOF_FILE = BASE / "step22_outer_oof_predictions.csv"
THRESHOLD_FILE = BASE / "step22_selected_thresholds.csv"

CLASSES = ["Diabetes", "Normal", "Prediabetes"]
MODELS = [
    "Logistic_Regression",
    "Random_Forest",
    "HistGradientBoosting",
]
TRAINING_TYPES = ["Unweighted", "Survey_Weighted"]

EXPECTED_PARTICIPANTS = 2254
EXPECTED_ROWS = 13524
TOL = 1e-8

errors = []


def check(condition, message):
    if condition:
        print(f"PASS: {message}")
    else:
        print(f"FAIL: {message}")
        errors.append(message)


def main():
    print("STEP22 READ-ONLY OOF VERIFICATION")
    print("=" * 55)

    oof = pd.read_csv(OOF_FILE)
    thresholds = pd.read_csv(THRESHOLD_FILE)

    required = {
        "SEQN", "Fold", "Model", "Training_Type", "Actual",
        "Survey_Weight", "Baseline_Prediction", "Adjusted_Prediction",
        "Selected_Diabetes_Multiplier",
        "Selected_Prediabetes_Multiplier",
        "Raw_Probability_Diabetes",
        "Raw_Probability_Normal",
        "Raw_Probability_Prediabetes",
        "Adjusted_Score_Diabetes",
        "Adjusted_Score_Normal",
        "Adjusted_Score_Prediabetes",
    }

    check(required.issubset(oof.columns),
          "All required OOF columns are present")

    if not required.issubset(oof.columns):
        print("Missing columns:", sorted(required - set(oof.columns)))
        return

    check(len(oof) == EXPECTED_ROWS,
          f"OOF row count is {EXPECTED_ROWS}")

    check(not oof.duplicated(
        ["SEQN", "Model", "Training_Type"]
    ).any(), "No duplicate participant/model/training records")

    expected_combinations = {
        (model, training)
        for model in MODELS
        for training in TRAINING_TYPES
    }

    observed_combinations = set(
        zip(oof["Model"], oof["Training_Type"])
    )

    check(observed_combinations == expected_combinations,
          "Exactly the expected six model/training combinations exist")

    group_sizes = oof.groupby(
        ["Model", "Training_Type"]
    ).size()

    check(
        len(group_sizes) == 6
        and (group_sizes == EXPECTED_PARTICIPANTS).all(),
        "Each model/training combination has 2,254 records"
    )

    reference_ids = None
    participant_sets_match = True

    for model, training in sorted(expected_combinations):
        group = oof[
            (oof["Model"] == model)
            & (oof["Training_Type"] == training)
        ]

        ids = set(group["SEQN"])

        if reference_ids is None:
            reference_ids = ids
        elif ids != reference_ids:
            participant_sets_match = False

    check(participant_sets_match,
          "All six combinations contain the same participants")

    check(
        oof["Actual"].isin(CLASSES).all(),
        "Actual labels belong to the three expected classes"
    )

    check(
        oof["Baseline_Prediction"].isin(CLASSES).all()
        and oof["Adjusted_Prediction"].isin(CLASSES).all(),
        "Both prediction columns contain valid class labels"
    )

    check(
        oof["Fold"].isin([1, 2, 3, 4, 5]).all(),
        "All fold assignments are between 1 and 5"
    )

    fold_counts = oof.groupby(
        ["Model", "Training_Type", "Fold"]
    ).size()

    check(
        len(fold_counts) == 30
        and (fold_counts > 0).all(),
        "All 30 model/training/fold combinations are represented"
    )

    numeric_columns = [
        "Survey_Weight",
        "Selected_Diabetes_Multiplier",
        "Selected_Prediabetes_Multiplier",
        "Raw_Probability_Diabetes",
        "Raw_Probability_Normal",
        "Raw_Probability_Prediabetes",
        "Adjusted_Score_Diabetes",
        "Adjusted_Score_Normal",
        "Adjusted_Score_Prediabetes",
    ]

    numeric = oof[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    check(
        np.isfinite(numeric.to_numpy()).all(),
        "All audited numeric fields are finite"
    )

    check(
        (numeric["Survey_Weight"] > 0).all(),
        "All survey weights are positive"
    )

    check(
        (numeric["Selected_Diabetes_Multiplier"] > 0).all()
        and (numeric["Selected_Prediabetes_Multiplier"] > 0).all(),
        "All selected threshold multipliers are positive"
    )

    raw_columns = [
        "Raw_Probability_Diabetes",
        "Raw_Probability_Normal",
        "Raw_Probability_Prediabetes",
    ]

    adjusted_columns = [
        "Adjusted_Score_Diabetes",
        "Adjusted_Score_Normal",
        "Adjusted_Score_Prediabetes",
    ]

    raw = numeric[raw_columns].to_numpy()
    adjusted = numeric[adjusted_columns].to_numpy()

    check(
        ((raw >= -TOL) & (raw <= 1 + TOL)).all(),
        "Raw probabilities are within [0, 1]"
    )

    check(
        np.allclose(raw.sum(axis=1), 1, atol=TOL, rtol=0),
        "Raw probability rows sum to one"
    )

    check(
        ((adjusted >= -TOL) & (adjusted <= 1 + TOL)).all(),
        "Adjusted scores are within [0, 1]"
    )

    check(
        np.allclose(adjusted.sum(axis=1), 1, atol=TOL, rtol=0),
        "Adjusted score rows sum to one"
    )

    # Reconstruct adjusted scores from raw probabilities
    # and the selected Diabetes/Prediabetes multipliers.
    diabetes_multiplier = numeric[
        "Selected_Diabetes_Multiplier"
    ].to_numpy()

    prediabetes_multiplier = numeric[
        "Selected_Prediabetes_Multiplier"
    ].to_numpy()

    reconstructed = raw.copy()
    reconstructed[:, 0] *= diabetes_multiplier
    reconstructed[:, 2] *= prediabetes_multiplier
    reconstructed /= reconstructed.sum(axis=1, keepdims=True)

    check(
        np.allclose(
            reconstructed,
            adjusted,
            atol=TOL,
            rtol=0
        ),
        "Stored adjusted scores reproduce the selected multipliers"
    )

    # Reconstruct argmax decisions using source class order.
    raw_argmax = np.array(CLASSES)[np.argmax(raw, axis=1)]
    adjusted_argmax = np.array(CLASSES)[
        np.argmax(reconstructed, axis=1)
    ]

    check(
        np.array_equal(
            raw_argmax,
            oof["Baseline_Prediction"].to_numpy()
        ),
        "Baseline predictions match raw-probability argmax"
    )

    check(
        np.array_equal(
            adjusted_argmax,
            oof["Adjusted_Prediction"].to_numpy()
        ),
        "Adjusted predictions match adjusted-score argmax"
    )

    # Independently compare each row's multipliers with the
    # saved threshold-selection record for its fold/model/type.
    threshold_keys = [
        "Outer_Fold", "Model", "Training_Type"
    ]

    expected_threshold_columns = {
        "Outer_Fold", "Model", "Training_Type",
        "Diabetes_Multiplier", "Prediabetes_Multiplier",
    }

    check(
        expected_threshold_columns.issubset(thresholds.columns),
        "Threshold-selection file has the required columns"
    )

    if expected_threshold_columns.issubset(thresholds.columns):
        merged = oof.merge(
            thresholds,
            left_on=["Fold", "Model", "Training_Type"],
            right_on=threshold_keys,
            how="left",
            validate="many_to_one",
            indicator=True,
        )

        check(
            (merged["_merge"] == "both").all(),
            "Every OOF row matches a saved threshold-selection record"
        )

        check(
            np.allclose(
                merged["Selected_Diabetes_Multiplier"],
                merged["Diabetes_Multiplier"],
                atol=TOL,
                rtol=0,
            )
            and np.allclose(
                merged["Selected_Prediabetes_Multiplier"],
                merged["Prediabetes_Multiplier"],
                atol=TOL,
                rtol=0,
            ),
            "OOF multipliers match the saved threshold table"
        )

    print("\nGROUP SIZES")
    print(group_sizes.to_string())

    print("\nFOLD COUNTS")
    print(fold_counts.to_string())

    print("\nFINAL RESULT")
    if errors:
        print(f"FAILED: {len(errors)} check(s) did not pass.")
    else:
        print("ALL CHECKS PASSED.")

    print("\nThis audit reads existing files only.")
    print("It does not fit models or modify Step22 outputs.")


if __name__ == "__main__":
    main()