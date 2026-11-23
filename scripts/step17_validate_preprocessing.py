
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nhanes_primary_modeling_cohort.csv"
)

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

TARGET = "A1C_Class"
FOLD_COLUMN = "Fold"

EXPECTED_FOLDS = [1, 2, 3, 4, 5]

EXPECTED_CLASSES = [
    "Diabetes",
    "Normal",
    "Prediabetes",
]


# ---------------------------------------------------------
# LOAD AND VALIDATE DATA
# ---------------------------------------------------------

data = pd.read_csv(DATA_PATH)

required_columns = (
    NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
    + [TARGET, FOLD_COLUMN]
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

if data[required_columns].isna().any().any():
    raise ValueError(
        "Missing values found in modelling fields."
    )

if sorted(data[FOLD_COLUMN].unique().tolist()) != EXPECTED_FOLDS:
    raise ValueError("Unexpected fold assignments.")

if sorted(data[TARGET].unique().tolist()) != EXPECTED_CLASSES:
    raise ValueError("Unexpected target classes.")


# ---------------------------------------------------------
# DEFINE PREPROCESSOR
# ---------------------------------------------------------

def build_preprocessor():

    numeric_transformer = StandardScaler()

    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        dtype=np.float64,
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_transformer,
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


# ---------------------------------------------------------
# FOLD-SPECIFIC PREPROCESSING VALIDATION
# ---------------------------------------------------------

reference_feature_names = None

print("=" * 65)
print("FOLD-SPECIFIC PREPROCESSING VALIDATION")
print("=" * 65)

for fold in EXPECTED_FOLDS:

    train = data.loc[data[FOLD_COLUMN] != fold].copy()
    test = data.loc[data[FOLD_COLUMN] == fold].copy()

    X_train = train[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    X_test = test[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    y_train = train[TARGET]
    y_test = test[TARGET]

    preprocessor = build_preprocessor()

    # Fit only on training participants.
    X_train_transformed = preprocessor.fit_transform(X_train)

    # Apply training-fitted transformations to held-out participants.
    X_test_transformed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out().tolist()

    if X_train_transformed.shape[1] != len(feature_names):
        raise ValueError(
            f"Training feature-name mismatch in fold {fold}."
        )

    if X_test_transformed.shape[1] != len(feature_names):
        raise ValueError(
            f"Validation feature-name mismatch in fold {fold}."
        )

    if not np.isfinite(X_train_transformed).all():
        raise ValueError(
            f"Non-finite training values in fold {fold}."
        )

    if not np.isfinite(X_test_transformed).all():
        raise ValueError(
            f"Non-finite validation values in fold {fold}."
        )

    if reference_feature_names is None:
        reference_feature_names = feature_names

    elif feature_names != reference_feature_names:
        raise ValueError(
            f"Feature columns differ across folds in fold {fold}."
        )

    if set(y_train.unique()) != set(EXPECTED_CLASSES):
        raise ValueError(
            f"Training fold {fold} does not contain all classes."
        )

    if set(y_test.unique()) != set(EXPECTED_CLASSES):
        raise ValueError(
            f"Validation fold {fold} does not contain all classes."
        )

    print(f"\nFOLD {fold}")
    print(f"Training participants: {len(train)}")
    print(f"Validation participants: {len(test)}")
    print(f"Training transformed shape: {X_train_transformed.shape}")
    print(f"Validation transformed shape: {X_test_transformed.shape}")
    print(f"Training classes: {y_train.nunique()}")
    print(f"Validation classes: {y_test.nunique()}")
    print("Finite training values: PASS")
    print("Finite validation values: PASS")
    print("Feature consistency: PASS")


# ---------------------------------------------------------
# FEATURE NAME AUDIT
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("TRANSFORMED FEATURE NAMES")
print("=" * 65)

for index, feature in enumerate(reference_feature_names, start=1):
    print(f"{index:02d}. {feature}")


# ---------------------------------------------------------
# FINAL REPORT
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("PREPROCESSING VALIDATION SUMMARY")
print("=" * 65)

print(f"Participants: {len(data)}")
print(f"Folds validated: {len(EXPECTED_FOLDS)}")
print(f"Original predictors: {len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)}")
print(f"Transformed predictors: {len(reference_feature_names)}")
print("Numerical preprocessing: StandardScaler")
print("Categorical preprocessing: OneHotEncoder")
print("Validation preprocessing fitted independently per fold.")
print("No classifier was fitted.")
print("\nSTATUS: ALL PREPROCESSING ASSERTIONS PASSED")
