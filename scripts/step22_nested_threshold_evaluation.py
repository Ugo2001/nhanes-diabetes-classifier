from pathlib import Path
from itertools import product
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    log_loss,
    confusion_matrix,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path.cwd()

COHORT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nhanes_primary_modeling_cohort.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "model_outputs"
    / "step22_nested_threshold_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

CLASSES = [
    "Diabetes",
    "Normal",
    "Prediabetes",
]

NUMERIC_FEATURES = [
    "RIDAGEYR",
    "BMXBMI",
]

CATEGORICAL_FEATURES = [
    "RIAGENDR",
    "RIDRETH1",
    "DMDEDUC2",
    "DMDMARTL",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET = "A1C_Class"
WEIGHT = "WTSAF2YR"
FOLD = "Fold"

THRESHOLD_VALUES = np.round(
    np.arange(0.25, 4.0001, 0.25),
    2,
)

# Normal remains the reference multiplier.
# Diabetes and Prediabetes multipliers are selected within
# the inner training procedure.
THRESHOLD_PAIRS = list(
    product(
        THRESHOLD_VALUES,
        THRESHOLD_VALUES,
    )
)


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def create_model(model_name):
    if model_name == "Logistic_Regression":
        return LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=5000,
            random_state=RANDOM_STATE,
        )

    if model_name == "Random_Forest":
        return RandomForestClassifier(
            n_estimators=500,
            criterion="gini",
            max_depth=None,
            min_samples_leaf=5,
            max_features="sqrt",
            bootstrap=True,
            class_weight=None,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    if model_name == "HistGradientBoosting":
        return HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_iter=300,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=RANDOM_STATE,
        )

    raise ValueError(f"Unknown model: {model_name}")


MODEL_NAMES = [
    "Logistic_Regression",
    "Random_Forest",
    "HistGradientBoosting",
]

TRAINING_TYPES = [
    "Unweighted",
    "Survey_Weighted",
]


# ============================================================
# PREPROCESSING
# ============================================================

def create_preprocessor():
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "onehot",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


# ============================================================
# VALIDATION AND DATA UTILITIES
# ============================================================

def validate_cohort(df):
    required_columns = (
        ["SEQN", FOLD, TARGET, WEIGHT]
        + FEATURES
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required cohort columns: {missing_columns}"
        )

    if df["SEQN"].duplicated().any():
        raise ValueError(
            "SEQN contains duplicate participants."
        )

    if df[required_columns].isna().any().any():
        missing_counts = (
            df[required_columns]
            .isna()
            .sum()
        )

        raise ValueError(
            "Missing values found in required columns:\n"
            f"{missing_counts[missing_counts > 0]}"
        )

    observed_classes = set(df[TARGET].unique())

    if observed_classes != set(CLASSES):
        raise ValueError(
            "Target classes do not match the expected classes. "
            f"Observed: {sorted(observed_classes)}"
        )

    if (df[WEIGHT] <= 0).any():
        raise ValueError(
            "Non-positive survey weights found."
        )

    folds = sorted(df[FOLD].unique())

    if len(folds) != 5:
        raise ValueError(
            f"Expected five folds; found {len(folds)}."
        )

    if not np.isfinite(
        df[WEIGHT].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Non-finite survey weights found."
        )

    return folds


def normalized_training_weights(weights):
    weights = np.asarray(weights, dtype=float)

    if np.any(weights <= 0):
        raise ValueError(
            "Training weights must be positive."
        )

    mean_weight = weights.mean()

    if not np.isfinite(mean_weight) or mean_weight <= 0:
        raise ValueError(
            "Invalid training-weight mean."
        )

    return weights / mean_weight


# ============================================================
# MODEL FITTING AND PROBABILITY EXTRACTION
# ============================================================

def fit_and_predict(
    train_df,
    prediction_df,
    model_name,
    training_type,
):
    """
    Fits preprocessing and model using only train_df.

    Returns probabilities in the fixed CLASSES order:
    Diabetes, Normal, Prediabetes.
    """

    preprocessor = create_preprocessor()

    X_train = preprocessor.fit_transform(
        train_df[FEATURES]
    )

    X_prediction = preprocessor.transform(
        prediction_df[FEATURES]
    )

    y_train = train_df[TARGET].astype(str)

    model = create_model(model_name)

    fit_arguments = {}

    if training_type == "Survey_Weighted":
        fit_arguments["sample_weight"] = (
            normalized_training_weights(
                train_df[WEIGHT].to_numpy()
            )
        )

    model.fit(
        X_train,
        y_train,
        **fit_arguments,
    )

    raw_probabilities = model.predict_proba(
        X_prediction
    )

    model_classes = list(model.classes_)

    probabilities = np.zeros(
        (len(prediction_df), len(CLASSES)),
        dtype=float,
    )

    for source_index, class_name in enumerate(model_classes):
        destination_index = CLASSES.index(class_name)

        probabilities[:, destination_index] = (
            raw_probabilities[:, source_index]
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            f"Non-finite probabilities from {model_name}."
        )

    if np.any(probabilities < -1e-12):
        raise ValueError(
            f"Negative probabilities from {model_name}."
        )

    row_sums = probabilities.sum(axis=1)

    if not np.allclose(
        row_sums,
        1.0,
        atol=1e-6,
    ):
        raise ValueError(
            f"Probability rows do not sum to one for {model_name}."
        )

    return probabilities


# ============================================================
# DECISION RULES
# ============================================================

def baseline_predictions(probabilities):
    indices = np.argmax(
        probabilities,
        axis=1,
    )

    return np.asarray(CLASSES)[indices]


def apply_threshold_multipliers(
    probabilities,
    diabetes_multiplier,
    prediabetes_multiplier,
):
    """
    Multiplies the raw class probabilities by the selected
    class-specific decision multipliers.

    The adjusted values are decision scores, not calibrated
    probability estimates.
    """

    adjusted_scores = probabilities.copy()

    adjusted_scores[:, CLASSES.index("Diabetes")] *= (
        diabetes_multiplier
    )

    adjusted_scores[:, CLASSES.index("Prediabetes")] *= (
        prediabetes_multiplier
    )

    adjusted_row_sums = adjusted_scores.sum(
        axis=1,
        keepdims=True,
    )

    adjusted_scores = (
        adjusted_scores / adjusted_row_sums
    )

    predictions = np.asarray(CLASSES)[
        np.argmax(adjusted_scores, axis=1)
    ]

    return predictions, adjusted_scores


def select_thresholds(
    actual,
    probabilities,
):
    """
    Selects Diabetes and Prediabetes multipliers using
    inner-fold out-of-fold predictions only.

    Objective: maximize macro-F1.

    Tie-break:
    choose the pair with the smallest total distance
    from the baseline multiplier pair (1.0, 1.0).
    """

    actual = np.asarray(actual)

    best_score = -np.inf
    best_distance = np.inf
    best_pair = None

    for diabetes_multiplier, prediabetes_multiplier in (
        THRESHOLD_PAIRS
    ):
        predictions, _ = apply_threshold_multipliers(
            probabilities,
            diabetes_multiplier,
            prediabetes_multiplier,
        )

        score = f1_score(
            actual,
            predictions,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        )

        distance = (
            abs(diabetes_multiplier - 1.0)
            + abs(prediabetes_multiplier - 1.0)
        )

        if score > best_score + 1e-12:
            best_score = score
            best_distance = distance
            best_pair = (
                diabetes_multiplier,
                prediabetes_multiplier,
            )

        elif abs(score - best_score) <= 1e-12:
            if distance < best_distance - 1e-12:
                best_distance = distance
                best_pair = (
                    diabetes_multiplier,
                    prediabetes_multiplier,
                )

            elif abs(distance - best_distance) <= 1e-12:
                if best_pair is None or (
                    diabetes_multiplier,
                    prediabetes_multiplier,
                ) < best_pair:
                    best_pair = (
                        diabetes_multiplier,
                        prediabetes_multiplier,
                    )

    if best_pair is None:
        raise RuntimeError(
            "Threshold selection failed."
        )

    return {
        "Diabetes_Multiplier": float(best_pair[0]),
        "Prediabetes_Multiplier": float(best_pair[1]),
        "Inner_Macro_F1": float(best_score),
    }


# ============================================================
# METRIC CALCULATIONS
# ============================================================

def calculate_overall_metrics(
    actual,
    predictions,
    raw_probabilities,
    weights,
):
    """
    Log-loss and Brier score use raw model probabilities.

    Predictions are supplied separately:
    baseline argmax or threshold-adjusted decisions.

    Brier score convention:
    mean of the per-participant sum of squared
    one-hot multiclass probability errors.
    """

    actual = np.asarray(actual)
    predictions = np.asarray(predictions)
    raw_probabilities = np.asarray(raw_probabilities)
    weights = np.asarray(weights, dtype=float)

    actual_indices = np.asarray(
        [CLASSES.index(value) for value in actual]
    )

    one_hot = np.eye(len(CLASSES))[
        actual_indices
    ]

    per_participant_brier = np.sum(
        (raw_probabilities - one_hot) ** 2,
        axis=1,
    )

    results = {}

    for evaluation_basis, sample_weight in [
        ("Unweighted", None),
        ("Survey_Weighted", weights),
    ]:
        results[f"{evaluation_basis}_Accuracy"] = (
            accuracy_score(
                actual,
                predictions,
                sample_weight=sample_weight,
            )
        )

        results[f"{evaluation_basis}_Balanced_Accuracy"] = (
            balanced_accuracy_score(
                actual,
                predictions,
                sample_weight=sample_weight,
            )
        )

        results[f"{evaluation_basis}_Macro_F1"] = (
            f1_score(
                actual,
                predictions,
                labels=CLASSES,
                average="macro",
                sample_weight=sample_weight,
                zero_division=0,
            )
        )

        results[f"{evaluation_basis}_Log_Loss_Raw"] = (
            log_loss(
                actual,
                raw_probabilities,
                labels=CLASSES,
                sample_weight=sample_weight,
            )
        )

        if sample_weight is None:
            results[f"{evaluation_basis}_Brier_Raw"] = (
                float(
                    np.mean(per_participant_brier)
                )
            )
        else:
            results[f"{evaluation_basis}_Brier_Raw"] = (
                float(
                    np.average(
                        per_participant_brier,
                        weights=sample_weight,
                    )
                )
            )

    return results


def calculate_class_metrics(
    actual,
    predictions,
    weights,
):
    actual = np.asarray(actual)
    predictions = np.asarray(predictions)
    weights = np.asarray(weights, dtype=float)

    records = []

    for evaluation_basis, sample_weight in [
        ("Unweighted", None),
        ("Survey_Weighted", weights),
    ]:
        precision, recall, f1, support = (
            precision_recall_fscore_support(
                actual,
                predictions,
                labels=CLASSES,
                average=None,
                sample_weight=sample_weight,
                zero_division=0,
            )
        )

        for index, class_name in enumerate(CLASSES):
            records.append(
                {
                    "Evaluation_Basis": evaluation_basis,
                    "Class": class_name,
                    "Precision": float(precision[index]),
                    "Recall": float(recall[index]),
                    "F1": float(f1[index]),
                    "Support": float(support[index]),
                }
            )

    return records


def calculate_confusion_records(
    actual,
    predictions,
    weights,
):
    records = []

    for evaluation_basis, sample_weight in [
        ("Unweighted", None),
        ("Survey_Weighted", weights),
    ]:
        matrix = confusion_matrix(
            actual,
            predictions,
            labels=CLASSES,
            sample_weight=sample_weight,
        )

        for actual_index, actual_class in enumerate(CLASSES):
            for predicted_index, predicted_class in enumerate(CLASSES):
                records.append(
                    {
                        "Evaluation_Basis": evaluation_basis,
                        "Actual_Class": actual_class,
                        "Predicted_Class": predicted_class,
                        "Count_or_Weighted_Count": float(
                            matrix[actual_index, predicted_index]
                        ),
                    }
                )

    return records


# ============================================================
# MAIN NESTED VALIDATION PROCEDURE
# ============================================================

def main():
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
    )

    print("=" * 72)
    print("STEP 22: NESTED THRESHOLD EVALUATION")
    print("=" * 72)

    if not COHORT_PATH.exists():
        raise FileNotFoundError(
            f"Frozen cohort not found: {COHORT_PATH}"
        )

    cohort = pd.read_csv(COHORT_PATH)

    folds = validate_cohort(cohort)

    print("\nCOHORT AUDIT")
    print("-" * 72)
    print(f"Participants: {len(cohort)}")
    print(f"Unique participants: {cohort['SEQN'].nunique()}")
    print(f"Outer folds: {folds}")
    print("\nTarget distribution:")
    print(cohort[TARGET].value_counts().reindex(CLASSES))
    print("\nFold distribution:")
    print(cohort[FOLD].value_counts().sort_index())

    print("\nThreshold grid:")
    print(f"Values per multiplier: {len(THRESHOLD_VALUES)}")
    print(f"Candidate multiplier pairs: {len(THRESHOLD_PAIRS)}")

    oof_records = []
    threshold_records = []

    fold_metric_records = []
    class_metric_records = []
    confusion_records = []

    completed_outer_fits = 0
    completed_inner_selections = 0

    # --------------------------------------------------------
    # Outer validation
    # --------------------------------------------------------

    for outer_fold in folds:
        print("\n" + "=" * 72)
        print(f"OUTER FOLD {outer_fold}")
        print("=" * 72)

        outer_train = cohort[
            cohort[FOLD] != outer_fold
        ].copy()

        outer_test = cohort[
            cohort[FOLD] == outer_fold
        ].copy()

        if outer_train.empty or outer_test.empty:
            raise ValueError(
                f"Empty train or test partition in fold {outer_fold}."
            )

        print(
            f"Outer training participants: {len(outer_train)}"
        )
        print(
            f"Outer test participants: {len(outer_test)}"
        )

        # ----------------------------------------------------
        # Each model and training type is evaluated separately
        # ----------------------------------------------------

        for model_name in MODEL_NAMES:
            for training_type in TRAINING_TYPES:

                print(
                    f"\nModel: {model_name} | "
                    f"Training: {training_type}"
                )

                # --------------------------------------------
                # Inner out-of-fold probability generation
                # --------------------------------------------

                inner_probability_parts = []
                inner_actual_parts = []

                inner_folds = [
                    fold
                    for fold in folds
                    if fold != outer_fold
                ]

                for inner_fold in inner_folds:
                    inner_train = outer_train[
                        outer_train[FOLD] != inner_fold
                    ].copy()

                    inner_validation = outer_train[
                        outer_train[FOLD] == inner_fold
                    ].copy()

                    if inner_train.empty or inner_validation.empty:
                        raise ValueError(
                            "Empty inner training or validation "
                            f"partition: outer={outer_fold}, "
                            f"inner={inner_fold}."
                        )

                    inner_probabilities = fit_and_predict(
                        train_df=inner_train,
                        prediction_df=inner_validation,
                        model_name=model_name,
                        training_type=training_type,
                    )

                    inner_probability_parts.append(
                        inner_probabilities
                    )

                    inner_actual_parts.append(
                        inner_validation[TARGET].to_numpy()
                    )

                inner_probabilities = np.vstack(
                    inner_probability_parts
                )

                inner_actual = np.concatenate(
                    inner_actual_parts
                )

                if len(inner_actual) != len(outer_train):
                    raise RuntimeError(
                        "Inner out-of-fold predictions do not "
                        "cover the complete outer training set."
                    )

                # --------------------------------------------
                # Select thresholds using inner predictions
                # --------------------------------------------

                selected = select_thresholds(
                    actual=inner_actual,
                    probabilities=inner_probabilities,
                )

                completed_inner_selections += 1

                diabetes_multiplier = (
                    selected["Diabetes_Multiplier"]
                )

                prediabetes_multiplier = (
                    selected["Prediabetes_Multiplier"]
                )

                threshold_records.append(
                    {
                        "Outer_Fold": outer_fold,
                        "Model": model_name,
                        "Training_Type": training_type,
                        **selected,
                    }
                )

                print(
                    "Selected multipliers: "
                    f"Diabetes={diabetes_multiplier:.2f}, "
                    f"Prediabetes={prediabetes_multiplier:.2f}"
                )

                print(
                    "Inner macro-F1: "
                    f"{selected['Inner_Macro_F1']:.6f}"
                )

                # --------------------------------------------
                # Refit on complete outer training partition
                # --------------------------------------------

                outer_probabilities = fit_and_predict(
                    train_df=outer_train,
                    prediction_df=outer_test,
                    model_name=model_name,
                    training_type=training_type,
                )

                completed_outer_fits += 1

                # --------------------------------------------
                # Generate baseline and adjusted decisions
                # --------------------------------------------

                baseline = baseline_predictions(
                    outer_probabilities
                )

                adjusted, adjusted_scores = (
                    apply_threshold_multipliers(
                        probabilities=outer_probabilities,
                        diabetes_multiplier=diabetes_multiplier,
                        prediabetes_multiplier=prediabetes_multiplier,
                    )
                )

                actual = outer_test[TARGET].to_numpy()
                weights = outer_test[WEIGHT].to_numpy(dtype=float)

                # --------------------------------------------
                # Store one wide OOF row per participant
                # --------------------------------------------

                for row_index in range(len(outer_test)):
                    record = {
                        "SEQN": int(
                            outer_test.iloc[row_index]["SEQN"]
                        ),
                        "Fold": int(outer_fold),
                        "Model": model_name,
                        "Training_Type": training_type,
                        "Actual": actual[row_index],
                        "Survey_Weight": float(
                            weights[row_index]
                        ),
                        "Baseline_Prediction": baseline[row_index],
                        "Adjusted_Prediction": adjusted[row_index],
                        "Selected_Diabetes_Multiplier": (
                            diabetes_multiplier
                        ),
                        "Selected_Prediabetes_Multiplier": (
                            prediabetes_multiplier
                        ),
                    }

                    for class_index, class_name in enumerate(CLASSES):
                        record[
                            f"Raw_Probability_{class_name}"
                        ] = float(
                            outer_probabilities[
                                row_index,
                                class_index,
                            ]
                        )

                        record[
                            f"Adjusted_Score_{class_name}"
                        ] = float(
                            adjusted_scores[
                                row_index,
                                class_index,
                            ]
                        )

                    oof_records.append(record)

                # --------------------------------------------
                # Fold-level metrics for both decision rules
                # --------------------------------------------

                for decision_type, predictions in [
                    ("Baseline", baseline),
                    ("Threshold_Adjusted", adjusted),
                ]:
                    overall = calculate_overall_metrics(
                        actual=actual,
                        predictions=predictions,
                        raw_probabilities=outer_probabilities,
                        weights=weights,
                    )

                    fold_metric_records.append(
                        {
                            "Outer_Fold": outer_fold,
                            "Model": model_name,
                            "Training_Type": training_type,
                            "Decision_Type": decision_type,
                            "N": len(actual),
                            **overall,
                        }
                    )

                    class_records = calculate_class_metrics(
                        actual=actual,
                        predictions=predictions,
                        weights=weights,
                    )

                    for record in class_records:
                        class_metric_records.append(
                            {
                                "Outer_Fold": outer_fold,
                                "Model": model_name,
                                "Training_Type": training_type,
                                "Decision_Type": decision_type,
                                **record,
                            }
                        )

                    matrix_records = calculate_confusion_records(
                        actual=actual,
                        predictions=predictions,
                        weights=weights,
                    )

                    for record in matrix_records:
                        confusion_records.append(
                            {
                                "Outer_Fold": outer_fold,
                                "Model": model_name,
                                "Training_Type": training_type,
                                "Decision_Type": decision_type,
                                **record,
                            }
                        )

                print(
                    "Completed outer evaluation for "
                    f"{model_name} / {training_type}."
                )

    # ========================================================
    # FINAL AGGREGATION
    # ========================================================

    print("\n" + "=" * 72)
    print("AGGREGATING OUTER-FOLD RESULTS")
    print("=" * 72)

    oof_df = pd.DataFrame(oof_records)
    thresholds_df = pd.DataFrame(threshold_records)
    fold_metrics_df = pd.DataFrame(fold_metric_records)
    class_metrics_df = pd.DataFrame(class_metric_records)
    confusion_df = pd.DataFrame(confusion_records)

    expected_oof_rows = (
        len(cohort)
        * len(MODEL_NAMES)
        * len(TRAINING_TYPES)
    )

    if len(oof_df) != expected_oof_rows:
        raise RuntimeError(
            f"Expected {expected_oof_rows} OOF rows; "
            f"found {len(oof_df)}."
        )

    if oof_df.duplicated(
        subset=["SEQN", "Model", "Training_Type"]
    ).any():
        raise RuntimeError(
            "Duplicate participant/model/training-type OOF rows found."
        )

    if len(thresholds_df) != (
        len(folds)
        * len(MODEL_NAMES)
        * len(TRAINING_TYPES)
    ):
        raise RuntimeError(
            "Unexpected number of selected-threshold records."
        )

    # --------------------------------------------------------
    # Pooled metrics
    #
    # IMPORTANT:
    # OOF data are stored in wide format. There is no
    # Decision_Type column in oof_df.
    #
    # Therefore, aggregate baseline and adjusted predictions
    # separately from their respective columns.
    # --------------------------------------------------------

    pooled_metric_records = []
    pooled_class_records = []
    pooled_confusion_records = []

    for (model_name, training_type), group in (
        oof_df.groupby(
            ["Model", "Training_Type"],
            sort=True,
        )
    ):
        actual = group["Actual"].to_numpy()
        weights = group["Survey_Weight"].to_numpy(dtype=float)

        raw_probabilities = np.column_stack(
            [
                group[f"Raw_Probability_{class_name}"].to_numpy(
                    dtype=float
                )
                for class_name in CLASSES
            ]
        )

        for decision_type, prediction_column in [
            ("Baseline", "Baseline_Prediction"),
            (
                "Threshold_Adjusted",
                "Adjusted_Prediction",
            ),
        ]:
            predictions = group[
                prediction_column
            ].to_numpy()

            overall = calculate_overall_metrics(
                actual=actual,
                predictions=predictions,
                raw_probabilities=raw_probabilities,
                weights=weights,
            )

            pooled_metric_records.append(
                {
                    "Model": model_name,
                    "Training_Type": training_type,
                    "Decision_Type": decision_type,
                    "N": len(group),
                    **overall,
                }
            )

            class_records = calculate_class_metrics(
                actual=actual,
                predictions=predictions,
                weights=weights,
            )

            for record in class_records:
                pooled_class_records.append(
                    {
                        "Model": model_name,
                        "Training_Type": training_type,
                        "Decision_Type": decision_type,
                        **record,
                    }
                )

            matrix_records = calculate_confusion_records(
                actual=actual,
                predictions=predictions,
                weights=weights,
            )

            for record in matrix_records:
                pooled_confusion_records.append(
                    {
                        "Model": model_name,
                        "Training_Type": training_type,
                        "Decision_Type": decision_type,
                        **record,
                    }
                )

    pooled_metrics_df = pd.DataFrame(
        pooled_metric_records
    )

    pooled_class_metrics_df = pd.DataFrame(
        pooled_class_records
    )

    pooled_confusion_df = pd.DataFrame(
        pooled_confusion_records
    )

    # ========================================================
    # SAVE OUTPUTS
    # ========================================================

    output_files = {
        "step22_outer_oof_predictions.csv": oof_df,
        "step22_selected_thresholds.csv": thresholds_df,
        "step22_fold_metrics.csv": fold_metrics_df,
        "step22_class_metrics.csv": class_metrics_df,
        "step22_confusion_matrices.csv": confusion_df,
        "step22_pooled_overall_metrics.csv": pooled_metrics_df,
        "step22_pooled_class_metrics.csv": pooled_class_metrics_df,
        "step22_pooled_confusion_matrices.csv": pooled_confusion_df,
    }

    for filename, dataframe in output_files.items():
        destination = OUTPUT_DIR / filename

        dataframe.to_csv(
            destination,
            index=False,
        )

        print(
            f"Saved: {destination}"
        )

    # ========================================================
    # FINAL VALIDATION
    # ========================================================

    probability_columns = [
        f"Raw_Probability_{class_name}"
        for class_name in CLASSES
    ]

    raw_probability_matrix = oof_df[
        probability_columns
    ].to_numpy(dtype=float)

    raw_probability_sums = (
        raw_probability_matrix.sum(axis=1)
    )

    if not np.isfinite(raw_probability_matrix).all():
        raise RuntimeError(
            "Non-finite raw probabilities in saved OOF data."
        )

    if not np.allclose(
        raw_probability_sums,
        1.0,
        atol=1e-6,
    ):
        raise RuntimeError(
            "Raw OOF probability rows do not sum to one."
        )

    adjusted_score_columns = [
        f"Adjusted_Score_{class_name}"
        for class_name in CLASSES
    ]

    adjusted_score_matrix = oof_df[
        adjusted_score_columns
    ].to_numpy(dtype=float)

    if not np.isfinite(adjusted_score_matrix).all():
        raise RuntimeError(
            "Non-finite adjusted scores in saved OOF data."
        )

    if not np.allclose(
        adjusted_score_matrix.sum(axis=1),
        1.0,
        atol=1e-6,
    ):
        raise RuntimeError(
            "Adjusted score rows do not sum to one."
        )

    # Save a concise run audit.
    audit = {
        "participants": int(len(cohort)),
        "outer_folds": [int(value) for value in folds],
        "models": MODEL_NAMES,
        "training_types": TRAINING_TYPES,
        "classes": CLASSES,
        "threshold_grid_values": [
            float(value)
            for value in THRESHOLD_VALUES
        ],
        "threshold_candidate_pairs": int(
            len(THRESHOLD_PAIRS)
        ),
        "completed_outer_fits": int(
            completed_outer_fits
        ),
        "completed_inner_threshold_selections": int(
            completed_inner_selections
        ),
        "expected_oof_rows": int(expected_oof_rows),
        "actual_oof_rows": int(len(oof_df)),
        "raw_probability_rows_sum_to_one": True,
        "adjusted_score_rows_sum_to_one": True,
        "log_loss_uses_raw_probabilities": True,
        "brier_uses_raw_probabilities": True,
        "threshold_selection_objective": "Macro_F1",
        "threshold_selection_data": "Inner out-of-fold predictions",
        "outer_test_data_used_for_threshold_selection": False,
    }

    audit_path = OUTPUT_DIR / "step22_run_audit.json"

    with open(
        audit_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            audit,
            file,
            indent=4,
        )

    print("\n" + "=" * 72)
    print("STEP 22 COMPLETED")
    print("=" * 72)

    print(f"Completed outer fits: {completed_outer_fits}")
    print(
        "Completed inner threshold selections: "
        f"{completed_inner_selections}"
    )
    print(f"OOF rows: {len(oof_df)}")
    print(f"Output directory: {OUTPUT_DIR}")

    print("\nPOOLED MACRO-F1")
    print("-" * 72)

    print(
        pooled_metrics_df[
            [
                "Model",
                "Training_Type",
                "Decision_Type",
                "Unweighted_Macro_F1",
                "Survey_Weighted_Macro_F1",
            ]
        ].to_string(index=False)
    )

    print("\nPOOLED BALANCED ACCURACY")
    print("-" * 72)

    print(
        pooled_metrics_df[
            [
                "Model",
                "Training_Type",
                "Decision_Type",
                "Unweighted_Balanced_Accuracy",
                "Survey_Weighted_Balanced_Accuracy",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()