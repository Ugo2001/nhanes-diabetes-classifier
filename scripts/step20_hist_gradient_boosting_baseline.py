
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
    confusion_matrix,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nhanes_primary_modeling_cohort.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "model_outputs"
    / "hist_gradient_boosting_baseline"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "A1C_Class"
ID_COLUMN = "SEQN"
FOLD_COLUMN = "Fold"
WEIGHT_COLUMN = "WTSAF2YR"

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

CLASS_ORDER = [
    "Normal",
    "Prediabetes",
    "Diabetes",
]

RANDOM_STATE = 42

# Fixed baseline configuration. No tuning is performed.
MODEL_PARAMETERS = {
    "learning_rate": 0.1,
    "max_iter": 300,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 20,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": RANDOM_STATE,
}


# ============================================================
# DATA LOADING AND VALIDATION
# ============================================================

print("=" * 70)
print("HISTOGRAM-BASED GRADIENT BOOSTING BASELINE")
print("FIVE-FOLD OUT-OF-FOLD EXPERIMENT")
print("=" * 70)

data = pd.read_csv(INPUT_FILE)

required_columns = (
    [ID_COLUMN, FOLD_COLUMN, TARGET, WEIGHT_COLUMN]
    + FEATURES
)

missing_columns = [
    column
    for column in required_columns
    if column not in data.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if data[ID_COLUMN].duplicated().any():
    raise ValueError("Duplicate participant IDs detected.")

if data[required_columns].isna().any().any():
    missing_counts = (
        data[required_columns]
        .isna()
        .sum()
    )
    raise ValueError(
        "Missing values detected:\n"
        f"{missing_counts[missing_counts > 0]}"
    )

if not np.isfinite(
    data[WEIGHT_COLUMN].to_numpy(dtype=float)
).all():
    raise ValueError("Non-finite survey weights detected.")

if (data[WEIGHT_COLUMN] <= 0).any():
    raise ValueError("Non-positive survey weights detected.")

if set(data[TARGET].unique()) != set(CLASS_ORDER):
    raise ValueError(
        "Unexpected target classes detected: "
        f"{sorted(data[TARGET].unique())}"
    )

if data[FOLD_COLUMN].nunique() != 5:
    raise ValueError("Expected exactly five folds.")

if not set(data[FOLD_COLUMN].unique()) == {1, 2, 3, 4, 5}:
    raise ValueError("Fold labels must be 1, 2, 3, 4, and 5.")

print(f"Participants: {len(data)}")
print(f"Unique participants: {data[ID_COLUMN].nunique()}")
print(f"Folds: {sorted(data[FOLD_COLUMN].unique())}")
print(f"Predictors: {len(FEATURES)}")
print(f"Target distribution:\n{data[TARGET].value_counts()}")


# ============================================================
# METRIC FUNCTION
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    y_probability,
    sample_weight=None,
):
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
            y_probability,
            labels=CLASS_ORDER,
            sample_weight=sample_weight,
        ),
    }


# ============================================================
# OUT-OF-FOLD STORAGE
# ============================================================

oof_records = []
fold_diagnostics = []

expected_feature_names = None

print("\nMODEL PARAMETERS")
for key, value in MODEL_PARAMETERS.items():
    print(f"{key}: {value}")


# ============================================================
# FIVE-FOLD TRAINING
# ============================================================

for fold in range(1, 6):

    print("\n" + "-" * 70)
    print(f"FOLD {fold}")
    print("-" * 70)

    training_data = data.loc[
        data[FOLD_COLUMN] != fold
    ].copy()

    validation_data = data.loc[
        data[FOLD_COLUMN] == fold
    ].copy()

    X_train = training_data[FEATURES]
    X_validation = validation_data[FEATURES]

    y_train = training_data[TARGET]
    y_validation = validation_data[TARGET]

    training_weights = (
        training_data[WEIGHT_COLUMN]
        .to_numpy(dtype=float)
    )

    validation_weights = (
        validation_data[WEIGHT_COLUMN]
        .to_numpy(dtype=float)
    )

    if set(y_train.unique()) != set(CLASS_ORDER):
        raise ValueError(
            f"Fold {fold}: training data does not contain all classes."
        )

    if set(y_validation.unique()) != set(CLASS_ORDER):
        raise ValueError(
            f"Fold {fold}: validation data does not contain all classes."
        )

    print(f"Training participants: {len(training_data)}")
    print(f"Validation participants: {len(validation_data)}")

    # --------------------------------------------------------
    # PREPROCESSING
    # --------------------------------------------------------

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                "passthrough",
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    X_train_transformed = preprocessor.fit_transform(
        X_train
    )

    X_validation_transformed = preprocessor.transform(
        X_validation
    )

    X_train_transformed = np.asarray(
        X_train_transformed,
        dtype=float,
    )

    X_validation_transformed = np.asarray(
        X_validation_transformed,
        dtype=float,
    )

    if not np.isfinite(X_train_transformed).all():
        raise ValueError(
            f"Fold {fold}: non-finite training features."
        )

    if not np.isfinite(X_validation_transformed).all():
        raise ValueError(
            f"Fold {fold}: non-finite validation features."
        )

    feature_names = list(
        preprocessor.get_feature_names_out()
    )

    feature_count = len(feature_names)

    if expected_feature_names is None:
        expected_feature_names = feature_names
    elif feature_names != expected_feature_names:
        raise ValueError(
            f"Fold {fold}: transformed feature names differ "
            "from previous folds."
        )

    print(f"Transformed features: {feature_count}")

    # --------------------------------------------------------
    # NORMALISE TRAINING WEIGHTS
    # --------------------------------------------------------

    training_weight_mean = float(
        training_weights.mean()
    )

    normalised_training_weights = (
        training_weights / training_weight_mean
    )

    if not np.isclose(
        normalised_training_weights.mean(),
        1.0,
        atol=1e-10,
    ):
        raise ValueError(
            f"Fold {fold}: normalised weights do not average 1."
        )

    # --------------------------------------------------------
    # WEIGHTED MODEL
    # --------------------------------------------------------

    weighted_model = HistGradientBoostingClassifier(
        **MODEL_PARAMETERS
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        weighted_model.fit(
            X_train_transformed,
            y_train,
            sample_weight=normalised_training_weights,
        )

    weighted_predictions = weighted_model.predict(
        X_validation_transformed
    )

    weighted_probabilities_raw = (
        weighted_model.predict_proba(
            X_validation_transformed
        )
    )

    weighted_class_positions = [
        list(weighted_model.classes_).index(label)
        for label in CLASS_ORDER
    ]

    weighted_probabilities = (
        weighted_probabilities_raw[
            :,
            weighted_class_positions,
        ]
    )

    print("Weighted model fitted.")

    # --------------------------------------------------------
    # UNWEIGHTED MODEL
    # --------------------------------------------------------

    unweighted_model = HistGradientBoostingClassifier(
        **MODEL_PARAMETERS
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        unweighted_model.fit(
            X_train_transformed,
            y_train,
        )

    unweighted_predictions = unweighted_model.predict(
        X_validation_transformed
    )

    unweighted_probabilities_raw = (
        unweighted_model.predict_proba(
            X_validation_transformed
        )
    )

    unweighted_class_positions = [
        list(unweighted_model.classes_).index(label)
        for label in CLASS_ORDER
    ]

    unweighted_probabilities = (
        unweighted_probabilities_raw[
            :,
            unweighted_class_positions,
        ]
    )

    print("Unweighted model fitted.")

    # --------------------------------------------------------
    # SAVE OUT-OF-FOLD PREDICTIONS
    # --------------------------------------------------------

    for model_name, predictions, probabilities in [
        (
            "Weighted",
            weighted_predictions,
            weighted_probabilities,
        ),
        (
            "Unweighted",
            unweighted_predictions,
            unweighted_probabilities,
        ),
    ]:

        for index, (_, participant) in enumerate(
            validation_data.iterrows()
        ):

            record = {
                ID_COLUMN: participant[ID_COLUMN],
                FOLD_COLUMN: fold,
                "Model": model_name,
                "Actual": y_validation.iloc[index],
                "Predicted": predictions[index],
                "Survey_Weight": validation_weights[index],
            }

            for class_index, class_name in enumerate(
                CLASS_ORDER
            ):
                record[
                    f"Probability_{class_name}"
                ] = probabilities[index, class_index]

            oof_records.append(record)

    # --------------------------------------------------------
    # FOLD DIAGNOSTICS
    # --------------------------------------------------------

    fold_diagnostics.append({
        "Fold": fold,
        "Training_N": len(training_data),
        "Validation_N": len(validation_data),
        "Training_Weight_Mean": training_weight_mean,
        "Normalised_Training_Weight_Mean": (
            normalised_training_weights.mean()
        ),
        "Weighted_Iterations": weighted_model.n_iter_,
        "Unweighted_Iterations": unweighted_model.n_iter_,
        "Transformed_Features": feature_count,
    })

    print("Fold completed.")


# ============================================================
# COMBINE OUT-OF-FOLD PREDICTIONS
# ============================================================

oof = pd.DataFrame(oof_records)

if len(oof) != len(data) * 2:
    raise ValueError(
        "Unexpected OOF prediction count."
    )

for model_name in ["Weighted", "Unweighted"]:

    model_oof = oof.loc[
        oof["Model"] == model_name
    ]

    if len(model_oof) != len(data):
        raise ValueError(
            f"{model_name}: incorrect OOF row count."
        )

    if model_oof[ID_COLUMN].nunique() != len(data):
        raise ValueError(
            f"{model_name}: duplicate or missing OOF participants."
        )

    if model_oof[ID_COLUMN].duplicated().any():
        raise ValueError(
            f"{model_name}: participant appears more than once."
        )


# ============================================================
# OVERALL METRICS
# ============================================================

overall_metric_records = []
class_metric_records = []

for model_name in ["Weighted", "Unweighted"]:

    model_oof = (
        oof.loc[oof["Model"] == model_name]
        .sort_values(ID_COLUMN)
        .reset_index(drop=True)
    )

    y_true = model_oof["Actual"]
    y_pred = model_oof["Predicted"]

    probability_columns = [
        f"Probability_{class_name}"
        for class_name in CLASS_ORDER
    ]

    probabilities = model_oof[
        probability_columns
    ].to_numpy(dtype=float)

    evaluation_sets = [
        (
            "Unweighted",
            None,
        ),
        (
            "Survey_Weighted",
            model_oof["Survey_Weight"].to_numpy(
                dtype=float
            ),
        ),
    ]

    for evaluation_name, evaluation_weights in evaluation_sets:

        metrics = calculate_metrics(
            y_true,
            y_pred,
            probabilities,
            sample_weight=evaluation_weights,
        )

        overall_metric_records.append({
            "Model": model_name,
            "Evaluation": evaluation_name,
            **metrics,
        })

        for class_name in CLASS_ORDER:

            class_precision = precision_score(
                y_true,
                y_pred,
                labels=[class_name],
                average="macro",
                zero_division=0,
                sample_weight=evaluation_weights,
            )

            class_recall = recall_score(
                y_true,
                y_pred,
                labels=[class_name],
                average="macro",
                zero_division=0,
                sample_weight=evaluation_weights,
            )

            class_f1 = f1_score(
                y_true,
                y_pred,
                labels=[class_name],
                average="macro",
                zero_division=0,
                sample_weight=evaluation_weights,
            )

            class_metric_records.append({
                "Model": model_name,
                "Evaluation": evaluation_name,
                "Class": class_name,
                "Precision": class_precision,
                "Recall": class_recall,
                "F1": class_f1,
            })


# ============================================================
# CONFUSION MATRICES
# ============================================================

for model_name in ["Weighted", "Unweighted"]:

    model_oof = (
        oof.loc[oof["Model"] == model_name]
        .sort_values(ID_COLUMN)
        .reset_index(drop=True)
    )

    for evaluation_name, evaluation_weights in [
        ("Unweighted", None),
        (
            "Survey_Weighted",
            model_oof["Survey_Weight"].to_numpy(
                dtype=float
            ),
        ),
    ]:

        matrix = confusion_matrix(
            model_oof["Actual"],
            model_oof["Predicted"],
            labels=CLASS_ORDER,
            sample_weight=evaluation_weights,
        )

        matrix_df = pd.DataFrame(
            matrix,
            index=[
                f"Actual_{class_name}"
                for class_name in CLASS_ORDER
            ],
            columns=[
                f"Predicted_{class_name}"
                for class_name in CLASS_ORDER
            ],
        )

        matrix_path = (
            OUTPUT_DIR
            / f"confusion_matrix_{model_name}_{evaluation_name}.csv"
        )

        matrix_df.to_csv(matrix_path)


# ============================================================
# SAVE OUTPUTS
# ============================================================

overall_metrics = pd.DataFrame(
    overall_metric_records
)

class_metrics = pd.DataFrame(
    class_metric_records
)

fold_diagnostics_df = pd.DataFrame(
    fold_diagnostics
)

oof_path = OUTPUT_DIR / "hist_gradient_boosting_oof_predictions.csv"
overall_path = OUTPUT_DIR / "hist_gradient_boosting_overall_metrics.csv"
class_path = OUTPUT_DIR / "hist_gradient_boosting_class_metrics.csv"
diagnostics_path = OUTPUT_DIR / "hist_gradient_boosting_fold_diagnostics.csv"

oof.to_csv(oof_path, index=False)
overall_metrics.to_csv(overall_path, index=False)
class_metrics.to_csv(class_path, index=False)
fold_diagnostics_df.to_csv(diagnostics_path, index=False)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("OVERALL OUT-OF-FOLD METRICS")
print("=" * 70)

print(
    overall_metrics.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    )
)

print("\n" + "=" * 70)
print("CLASS-SPECIFIC METRICS")
print("=" * 70)

print(
    class_metrics.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    )
)

print("\n" + "=" * 70)
print("FOLD DIAGNOSTICS")
print("=" * 70)

print(
    fold_diagnostics_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    )
)

print("\n" + "=" * 70)
print("OUTPUT FILES")
print("=" * 70)

for path in [
    oof_path,
    overall_path,
    class_path,
    diagnostics_path,
    *sorted(OUTPUT_DIR.glob("confusion_matrix_*.csv")),
]:
    print(path)

print(f"\nOut-of-fold participants: {oof[ID_COLUMN].nunique()}")
print(f"Unique source participants: {data[ID_COLUMN].nunique()}")
print("Weighted fits: 5")
print("Unweighted fits: 5")
print("Hyperparameter tuning: None")
print("Class balancing: None")

print("\nSTATUS: HIST GRADIENT BOOSTING BASELINE COMPLETED")
