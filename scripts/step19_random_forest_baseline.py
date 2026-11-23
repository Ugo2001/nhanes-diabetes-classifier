
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import OneHotEncoder


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nhanes_primary_modeling_cohort.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "model_outputs"
    / "random_forest_baseline"
)

NUMERIC_FEATURES = ["RIDAGEYR", "BMXBMI"]

CATEGORICAL_FEATURES = [
    "RIAGENDR",
    "RIDRETH1",
    "DMDEDUC2",
    "DMDMARTL",
]

PREDICTORS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET = "A1C_Class"
FOLD_COLUMN = "Fold"
WEIGHT_COLUMN = "WTSAF2YR"

CLASSES = ["Diabetes", "Normal", "Prediabetes"]
FOLDS = [1, 2, 3, 4, 5]

RANDOM_STATE = 42

N_ESTIMATORS = 500
MIN_SAMPLES_LEAF = 5


# =========================================================
# LOAD AND VALIDATE DATA
# =========================================================

data = pd.read_csv(DATA_PATH)

required_columns = (
    PREDICTORS
    + [TARGET, FOLD_COLUMN, WEIGHT_COLUMN, "SEQN"]
)

missing_columns = [
    c for c in required_columns if c not in data.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if data[required_columns].isna().any().any():
    raise ValueError("Missing values in modelling fields.")

if sorted(data[TARGET].unique().tolist()) != sorted(CLASSES):
    raise ValueError("Unexpected target classes.")

if sorted(data[FOLD_COLUMN].unique().tolist()) != FOLDS:
    raise ValueError("Unexpected fold assignments.")

if (data[WEIGHT_COLUMN] <= 0).any():
    raise ValueError("Non-positive survey weights detected.")

if data["SEQN"].duplicated().any():
    raise ValueError("Duplicate participant identifiers.")


# =========================================================
# PREPROCESSOR
# =========================================================

def build_preprocessor():

    categorical_transformer = OneHotEncoder(
        categories=[
            [1.0, 2.0],
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ],
        drop="first",
        handle_unknown="ignore",
        sparse_output=False,
        dtype=np.float64,
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                "passthrough",
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


# =========================================================
# MODEL
# =========================================================

def build_model():

    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        max_features="sqrt",
        bootstrap=True,
        class_weight=None,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


# =========================================================
# CROSS-VALIDATION
# =========================================================

oof_records = []
fold_records = []

print("=" * 70)
print("RANDOM FOREST BASELINE")
print("FIVE-FOLD OUT-OF-FOLD EXPERIMENT")
print("=" * 70)

print(f"Trees: {N_ESTIMATORS}")
print(f"Minimum samples per leaf: {MIN_SAMPLES_LEAF}")
print("Maximum depth: None")
print("Maximum features: sqrt")
print("Class weighting: None")
print("Training comparisons: weighted and unweighted")

for fold in FOLDS:

    print("\n" + "-" * 70)
    print(f"FOLD {fold}")
    print("-" * 70)

    train = data.loc[data[FOLD_COLUMN] != fold].copy()
    test = data.loc[data[FOLD_COLUMN] == fold].copy()

    X_train = train[PREDICTORS]
    X_test = test[PREDICTORS]

    y_train = train[TARGET]
    y_test = test[TARGET]

    train_weights = train[WEIGHT_COLUMN].to_numpy(dtype=float)
    validation_weights = test[WEIGHT_COLUMN].to_numpy(dtype=float)

    # Fit preprocessing only on training data.
    preprocessor = build_preprocessor()

    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    if not np.isfinite(X_train_transformed).all():
        raise ValueError(f"Non-finite training values in fold {fold}.")

    if not np.isfinite(X_test_transformed).all():
        raise ValueError(f"Non-finite validation values in fold {fold}.")

    if X_train_transformed.shape[1] != 16:
        raise ValueError(
            f"Expected 16 features in fold {fold}; "
            f"found {X_train_transformed.shape[1]}."
        )

    # Normalise training weights to mean 1.
    normalised_weights = train_weights / train_weights.mean()

    if not np.isclose(normalised_weights.mean(), 1.0):
        raise ValueError(f"Weight normalisation failed in fold {fold}.")

    # Weighted model.
    weighted_model = build_model()

    weighted_model.fit(
        X_train_transformed,
        y_train,
        sample_weight=normalised_weights,
    )

    weighted_predictions = weighted_model.predict(X_test_transformed)
    weighted_probabilities = weighted_model.predict_proba(
        X_test_transformed
    )

    # Unweighted comparison model.
    unweighted_model = build_model()

    unweighted_model.fit(
        X_train_transformed,
        y_train,
    )

    unweighted_predictions = unweighted_model.predict(
        X_test_transformed
    )

    unweighted_probabilities = unweighted_model.predict_proba(
        X_test_transformed
    )

    if weighted_model.classes_.tolist() != CLASSES:
        raise ValueError(f"Unexpected weighted class order in fold {fold}.")

    if unweighted_model.classes_.tolist() != CLASSES:
        raise ValueError(f"Unexpected unweighted class order in fold {fold}.")

    # Save held-out predictions.
    for i, (_, participant) in enumerate(test.iterrows()):

        record = {
            "SEQN": participant["SEQN"],
            "Fold": fold,
            "Actual": y_test.iloc[i],
            "Survey_Weight": validation_weights[i],
            "Weighted_Prediction": weighted_predictions[i],
            "Unweighted_Prediction": unweighted_predictions[i],
        }

        for j, class_name in enumerate(CLASSES):

            record[f"Weighted_Probability_{class_name}"] = (
                weighted_probabilities[i, j]
            )

            record[f"Unweighted_Probability_{class_name}"] = (
                unweighted_probabilities[i, j]
            )

        oof_records.append(record)

    fold_records.append({
        "Fold": fold,
        "Training_N": len(train),
        "Validation_N": len(test),
        "Training_Weight_Mean": train_weights.mean(),
        "Normalised_Training_Weight_Mean": normalised_weights.mean(),
        "Weighted_Trees": weighted_model.n_estimators,
        "Unweighted_Trees": unweighted_model.n_estimators,
        "Transformed_Features": X_train_transformed.shape[1],
    })

    print(f"Training participants: {len(train)}")
    print(f"Validation participants: {len(test)}")
    print(f"Transformed features: {X_train_transformed.shape[1]}")
    print("Weighted model fitted.")
    print("Unweighted model fitted.")
    print("Fold completed.")


# =========================================================
# OUT-OF-FOLD INTEGRITY
# =========================================================

oof = pd.DataFrame(oof_records)

if len(oof) != len(data):
    raise ValueError("Out-of-fold prediction count mismatch.")

if oof["SEQN"].duplicated().any():
    raise ValueError("Duplicate out-of-fold participants.")

if set(oof["SEQN"]) != set(data["SEQN"]):
    raise ValueError("Out-of-fold participant coverage mismatch.")


# =========================================================
# OVERALL METRICS
# =========================================================

y_true = oof["Actual"]
survey_weights = oof["Survey_Weight"].to_numpy()

metric_records = []

for model_type in ["Weighted", "Unweighted"]:

    predictions = oof[f"{model_type}_Prediction"]

    probability_columns = [
        f"{model_type}_Probability_{c}"
        for c in CLASSES
    ]

    probabilities = oof[probability_columns].to_numpy()

    for evaluation_type, metric_weights in [
        ("Unweighted", None),
        ("Survey_Weighted", survey_weights),
    ]:

        metric_records.append({
            "Model": model_type,
            "Evaluation": evaluation_type,
            "Accuracy": accuracy_score(
                y_true, predictions, sample_weight=metric_weights
            ),
            "Balanced_Accuracy": balanced_accuracy_score(
                y_true, predictions, sample_weight=metric_weights
            ),
            "Macro_Precision": precision_score(
                y_true,
                predictions,
                labels=CLASSES,
                average="macro",
                sample_weight=metric_weights,
                zero_division=0,
            ),
            "Macro_Recall": recall_score(
                y_true,
                predictions,
                labels=CLASSES,
                average="macro",
                sample_weight=metric_weights,
                zero_division=0,
            ),
            "Macro_F1": f1_score(
                y_true,
                predictions,
                labels=CLASSES,
                average="macro",
                sample_weight=metric_weights,
                zero_division=0,
            ),
            "Log_Loss": log_loss(
                y_true,
                probabilities,
                labels=CLASSES,
                sample_weight=metric_weights,
            ),
        })

metrics = pd.DataFrame(metric_records)


# =========================================================
# CLASS-SPECIFIC METRICS
# =========================================================

class_records = []

for model_type in ["Weighted", "Unweighted"]:

    predictions = oof[f"{model_type}_Prediction"]

    for evaluation_type, metric_weights in [
        ("Unweighted", None),
        ("Survey_Weighted", survey_weights),
    ]:

        for class_name in CLASSES:

            actual_binary = (y_true == class_name).astype(int)
            predicted_binary = (predictions == class_name).astype(int)

            class_records.append({
                "Model": model_type,
                "Evaluation": evaluation_type,
                "Class": class_name,
                "Precision": precision_score(
                    actual_binary,
                    predicted_binary,
                    sample_weight=metric_weights,
                    zero_division=0,
                ),
                "Recall": recall_score(
                    actual_binary,
                    predicted_binary,
                    sample_weight=metric_weights,
                    zero_division=0,
                ),
                "F1": f1_score(
                    actual_binary,
                    predicted_binary,
                    sample_weight=metric_weights,
                    zero_division=0,
                ),
            })

class_metrics = pd.DataFrame(class_records)


# =========================================================
# CONFUSION MATRICES
# =========================================================

confusion_outputs = {}

for model_type in ["Weighted", "Unweighted"]:

    predictions = oof[f"{model_type}_Prediction"]

    for evaluation_type, metric_weights in [
        ("Unweighted", None),
        ("Survey_Weighted", survey_weights),
    ]:

        matrix = confusion_matrix(
            y_true,
            predictions,
            labels=CLASSES,
            sample_weight=metric_weights,
        )

        confusion_outputs[f"{model_type}_{evaluation_type}"] = (
            pd.DataFrame(
                matrix,
                index=[f"Actual_{c}" for c in CLASSES],
                columns=[f"Predicted_{c}" for c in CLASSES],
            )
        )


# =========================================================
# SAVE OUTPUTS
# =========================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

oof.to_csv(
    OUTPUT_DIR / "random_forest_oof_predictions.csv",
    index=False,
)

metrics.to_csv(
    OUTPUT_DIR / "random_forest_overall_metrics.csv",
    index=False,
)

class_metrics.to_csv(
    OUTPUT_DIR / "random_forest_class_metrics.csv",
    index=False,
)

pd.DataFrame(fold_records).to_csv(
    OUTPUT_DIR / "random_forest_fold_diagnostics.csv",
    index=False,
)

for name, matrix_df in confusion_outputs.items():

    matrix_df.to_csv(
        OUTPUT_DIR / f"confusion_matrix_{name}.csv"
    )


# =========================================================
# REPORT
# =========================================================

print("\n" + "=" * 70)
print("OVERALL OUT-OF-FOLD METRICS")
print("=" * 70)
print(metrics.round(4).to_string(index=False))

print("\n" + "=" * 70)
print("CLASS-SPECIFIC METRICS")
print("=" * 70)
print(class_metrics.round(4).to_string(index=False))

print("\n" + "=" * 70)
print("FOLD DIAGNOSTICS")
print("=" * 70)
print(pd.DataFrame(fold_records).round(4).to_string(index=False))

print("\n" + "=" * 70)
print("OUTPUT FILES")
print("=" * 70)

for path in sorted(OUTPUT_DIR.glob("*.csv")):
    print(path)

print("\nOut-of-fold participants:", len(oof))
print("Unique out-of-fold participants:", oof["SEQN"].nunique())
print("Weighted fits:", len(FOLDS))
print("Unweighted fits:", len(FOLDS))
print("Hyperparameter tuning: None")
print("\nSTATUS: RANDOM FOREST BASELINE COMPLETED")
