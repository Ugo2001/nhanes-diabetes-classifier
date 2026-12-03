
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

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
    / "step27_final_logistic_regression"
)

MODEL_PATH = OUTPUT_DIR / "final_logistic_regression_pipeline.joblib"
METADATA_PATH = OUTPUT_DIR / "final_model_metadata.json"
AUDIT_PATH = OUTPUT_DIR / "final_model_training_audit.json"
COEFFICIENTS_PATH = OUTPUT_DIR / "final_model_coefficients.csv"
INTERCEPTS_PATH = OUTPUT_DIR / "final_model_intercepts.csv"
FEATURES_PATH = OUTPUT_DIR / "final_model_feature_names.csv"

RANDOM_STATE = 42

TARGET = "A1C_Class"
WEIGHT = "WTSAF2YR"
PARTICIPANT_ID = "SEQN"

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

# These are the provisional fixed multipliers selected from
# the five nested outer-fold threshold selections.
THRESHOLD_MULTIPLIERS = {
    "Diabetes": 3.00,
    "Normal": 1.00,
    "Prediabetes": 1.75,
}

EXPECTED_ROWS = 2254

EXPECTED_CLASS_COUNTS = {
    "Diabetes": 342,
    "Normal": 1219,
    "Prediabetes": 693,
}


# ============================================================
# UTILITIES
# ============================================================

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def build_pipeline():
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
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

    preprocessor = ColumnTransformer(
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

    model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=5000,
        random_state=RANDOM_STATE,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )


def apply_decision_multipliers(probabilities, class_order):
    adjusted_scores = probabilities.copy()

    for column_index, class_name in enumerate(class_order):
        adjusted_scores[:, column_index] *= (
            THRESHOLD_MULTIPLIERS[class_name]
        )

    row_totals = adjusted_scores.sum(axis=1, keepdims=True)

    if np.any(row_totals <= 0):
        raise ValueError(
            "Invalid adjusted decision scores: non-positive row total."
        )

    adjusted_scores = adjusted_scores / row_totals

    predictions = np.asarray(class_order)[
        np.argmax(adjusted_scores, axis=1)
    ]

    return adjusted_scores, predictions


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("STEP27: FINAL LOGISTIC REGRESSION FIT")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Verify project and input paths
    # --------------------------------------------------------

    if not COHORT_PATH.exists():
        raise FileNotFoundError(
            f"Frozen modeling cohort not found:\n{COHORT_PATH}"
        )

    if not (PROJECT_ROOT / "scripts").exists():
        raise FileNotFoundError(
            "Run this script from the project root directory."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_files = [
        MODEL_PATH,
        METADATA_PATH,
        AUDIT_PATH,
        COEFFICIENTS_PATH,
        INTERCEPTS_PATH,
        FEATURES_PATH,
    ]

    existing_files = [
        str(path)
        for path in output_files
        if path.exists()
    ]

    if existing_files:
        raise FileExistsError(
            "The following final-model artifacts already exist. "
            "The script will not overwrite them:\n"
            + "\n".join(existing_files)
        )

    print("\nINPUT COHORT")
    print(COHORT_PATH)

    # --------------------------------------------------------
    # 2. Load and validate frozen cohort
    # --------------------------------------------------------

    df = pd.read_csv(COHORT_PATH)

    required_columns = (
        FEATURES
        + [
            TARGET,
            WEIGHT,
            PARTICIPANT_ID,
        ]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} rows, found {len(df)}."
        )

    if df[PARTICIPANT_ID].isna().any():
        raise ValueError("Participant IDs contain missing values.")

    if df[PARTICIPANT_ID].duplicated().any():
        raise ValueError("Duplicate participant IDs detected.")

    if df[TARGET].isna().any():
        raise ValueError("Target contains missing values.")

    observed_classes = set(df[TARGET].unique())
    expected_classes = set(CLASSES)

    if observed_classes != expected_classes:
        raise ValueError(
            "Unexpected target classes.\n"
            f"Expected: {expected_classes}\n"
            f"Observed: {observed_classes}"
        )

    class_counts = (
        df[TARGET]
        .value_counts()
        .reindex(CLASSES)
        .to_dict()
    )

    class_counts = {
        key: int(value)
        for key, value in class_counts.items()
    }

    if class_counts != EXPECTED_CLASS_COUNTS:
        raise ValueError(
            "Class counts do not match the frozen cohort audit.\n"
            f"Expected: {EXPECTED_CLASS_COUNTS}\n"
            f"Observed: {class_counts}"
        )

    if df[WEIGHT].isna().any():
        raise ValueError("Survey weights contain missing values.")

    if (df[WEIGHT] <= 0).any():
        raise ValueError(
            "Non-positive survey weights detected."
        )

    for column in NUMERIC_FEATURES:
        numeric_values = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        if numeric_values.notna().sum() == 0:
            raise ValueError(
                f"Numeric feature {column} has no valid values."
            )

        if not np.isfinite(
            numeric_values.dropna().to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"Non-finite values detected in {column}."
            )

        df[column] = numeric_values

    # --------------------------------------------------------
    # 3. Prepare predictors and target
    # --------------------------------------------------------

    X = df[FEATURES].copy()
    y = df[TARGET].astype(str).copy()

    if len(X) != len(y):
        raise ValueError(
            "Predictor and target row counts do not match."
        )

    print("\nCOHORT VALIDATION")
    print(f"Participants: {len(df)}")
    print(f"Unique participants: {df[PARTICIPANT_ID].nunique()}")
    print(f"Class counts: {class_counts}")
    print(f"Predictor count: {len(FEATURES)}")
    print(f"Missing predictor cells: {int(X.isna().sum().sum())}")

    # --------------------------------------------------------
    # 4. Build and fit final pipeline
    # --------------------------------------------------------

    pipeline = build_pipeline()

    print("\nMODEL CONFIGURATION")
    print("Algorithm: Logistic Regression")
    print("C: 1.0")
    print("Solver: lbfgs")
    print("Maximum iterations: 5000")
    print("Class weighting: None")
    print("Training sample weights: Not supplied")
    print("Training cohort: Full frozen cohort")

    print("\nFITTING FINAL MODEL...")

    # Intentionally unweighted training:
    # WTSAF2YR is not passed to pipeline.fit().
    pipeline.fit(X, y)

    fitted_model = pipeline.named_steps["classifier"]
    fitted_preprocessor = pipeline.named_steps["preprocessor"]

    model_classes = [
        str(value)
        for value in fitted_model.classes_
    ]

    if model_classes != CLASSES:
        raise ValueError(
            "Fitted model class order differs from expected order.\n"
            f"Expected: {CLASSES}\n"
            f"Observed: {model_classes}"
        )

    # --------------------------------------------------------
    # 5. Validate fitted pipeline
    # --------------------------------------------------------

    raw_probabilities = pipeline.predict_proba(X)

    if raw_probabilities.shape != (
        len(df),
        len(CLASSES),
    ):
        raise ValueError(
            "Unexpected probability matrix dimensions."
        )

    if not np.isfinite(raw_probabilities).all():
        raise ValueError(
            "Non-finite probability values detected."
        )

    if (raw_probabilities < 0).any():
        raise ValueError(
            "Negative probability values detected."
        )

    if not np.allclose(
        raw_probabilities.sum(axis=1),
        1.0,
        atol=1e-8,
    ):
        raise ValueError(
            "Raw probability rows do not sum to one."
        )

    adjusted_scores, adjusted_predictions = (
        apply_decision_multipliers(
            raw_probabilities,
            model_classes,
        )
    )

    if not np.isfinite(adjusted_scores).all():
        raise ValueError(
            "Non-finite adjusted decision scores detected."
        )

    if not np.allclose(
        adjusted_scores.sum(axis=1),
        1.0,
        atol=1e-8,
    ):
        raise ValueError(
            "Adjusted score rows do not sum to one."
        )

    print("\nFITTED PIPELINE VALIDATION")
    print(f"Model classes: {model_classes}")
    print(f"Probability matrix: {raw_probabilities.shape}")
    print("Raw probabilities finite: YES")
    print("Raw probability rows sum to one: YES")
    print("Adjusted decision scores finite: YES")
    print("Adjusted score rows sum to one: YES")

    # --------------------------------------------------------
    # 6. Extract feature names and coefficients
    # --------------------------------------------------------

    feature_names = (
        fitted_preprocessor.get_feature_names_out()
    )

    coefficient_matrix = fitted_model.coef_
    intercept_values = fitted_model.intercept_

    if coefficient_matrix.shape != (
        len(CLASSES),
        len(feature_names),
    ):
        raise ValueError(
            "Coefficient dimensions do not match feature names."
        )

    coefficient_records = []

    for class_index, class_name in enumerate(model_classes):
        for feature_index, feature_name in enumerate(feature_names):
            coefficient_records.append(
                {
                    "Class": class_name,
                    "Feature": str(feature_name),
                    "Coefficient": float(
                        coefficient_matrix[
                            class_index,
                            feature_index,
                        ]
                    ),
                }
            )

    coefficients_df = pd.DataFrame(
        coefficient_records
    )

    intercepts_df = pd.DataFrame(
        {
            "Class": model_classes,
            "Intercept": [
                float(value)
                for value in intercept_values
            ],
        }
    )

    features_df = pd.DataFrame(
        {
            "Feature_Index": range(len(feature_names)),
            "Feature": [
                str(value)
                for value in feature_names
            ],
        }
    )

    # --------------------------------------------------------
    # 7. Save fitted pipeline
    # --------------------------------------------------------

    joblib.dump(
        pipeline,
        MODEL_PATH,
    )

    coefficients_df.to_csv(
        COEFFICIENTS_PATH,
        index=False,
    )

    intercepts_df.to_csv(
        INTERCEPTS_PATH,
        index=False,
    )

    features_df.to_csv(
        FEATURES_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # 8. Reload and verify saved pipeline
    # --------------------------------------------------------

    reloaded_pipeline = joblib.load(MODEL_PATH)

    check_rows = min(25, len(X))
    X_check = X.iloc[:check_rows].copy()

    original_check = pipeline.predict_proba(X_check)
    reloaded_check = reloaded_pipeline.predict_proba(X_check)

    reload_probabilities_match = bool(
        np.allclose(
            original_check,
            reloaded_check,
            atol=1e-12,
            rtol=1e-12,
        )
    )

    if not reload_probabilities_match:
        raise ValueError(
            "Reloaded pipeline probabilities differ from "
            "the original fitted pipeline."
        )

    original_predictions = pipeline.predict(X_check)
    reloaded_predictions = reloaded_pipeline.predict(X_check)

    reload_predictions_match = bool(
        np.array_equal(
            original_predictions,
            reloaded_predictions,
        )
    )

    if not reload_predictions_match:
        raise ValueError(
            "Reloaded pipeline predictions differ from "
            "the original fitted pipeline."
        )

    # --------------------------------------------------------
    # 9. Create metadata
    # --------------------------------------------------------

    cohort_hash = sha256_file(COHORT_PATH)

    metadata = {
        "project": "NHANES Diabetes Classification",
        "step": 27,
        "model_status": "Final full-cohort fit completed",
        "model_type": "Logistic Regression",
        "training_date_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "cohort": {
            "file": str(COHORT_PATH.relative_to(PROJECT_ROOT)),
            "sha256": cohort_hash,
            "participant_count": int(len(df)),
            "class_counts": class_counts,
        },

        "target": TARGET,
        "class_order": model_classes,

        "predictors": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "all": FEATURES,
            "excluded_fields": [
                PARTICIPANT_ID,
                WEIGHT,
                "SDMVSTRA",
                "SDMVPSU",
                "Fold",
                "PSU_Group",
            ],
        },

        "preprocessing": {
            "numeric_imputation": "Median",
            "numeric_scaling": "StandardScaler",
            "categorical_imputation": "Most frequent",
            "categorical_encoding": "OneHotEncoder",
            "onehot_drop": "first",
            "handle_unknown": "ignore",
        },

        "model_parameters": {
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 5000,
            "random_state": RANDOM_STATE,
            "class_weight": None,
            "training_sample_weights_supplied": False,
        },

        "decision_rule": {
            "method": "Class-specific probability multipliers",
            "multipliers": THRESHOLD_MULTIPLIERS,
            "threshold_origin": (
                "Median/mode summary of the five nested "
                "outer-fold threshold selections for the "
                "provisional Logistic Regression unweighted "
                "candidate."
            ),
            "interpretation": (
                "Multipliers alter class decision scores. "
                "The resulting adjusted scores must not be "
                "interpreted as calibrated probability estimates."
            ),
        },

        "software": {
            "python": sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },

        "evaluation_note": (
            "The final full-cohort fit is not an independent "
            "performance evaluation. Report nested outer-fold "
            "results from Step22 and subsequent robustness "
            "analyses as the model evaluation evidence."
        ),
    }

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # 10. Create training audit
    # --------------------------------------------------------

    audit = {
        "step": 27,
        "status": "COMPLETED",
        "final_model_selected_provisionally": True,
        "model": "Logistic Regression",
        "training_type": "Unweighted",
        "participants_fitted": int(len(df)),
        "class_counts": class_counts,
        "predictor_count_before_encoding": int(len(FEATURES)),
        "predictor_count_after_encoding": int(len(feature_names)),
        "model_class_order": model_classes,
        "sample_weights_passed": False,
        "survey_weights_used_as_predictors": False,
        "threshold_multipliers": THRESHOLD_MULTIPLIERS,
        "raw_probabilities_valid": True,
        "adjusted_scores_valid": True,
        "saved_pipeline_reload_test": {
            "rows_tested": int(check_rows),
            "probabilities_match": reload_probabilities_match,
            "predictions_match": reload_predictions_match,
        },
        "training_set_performance_reported": False,
        "independent_evaluation_performed": False,
        "cohort_sha256": cohort_hash,
        "artifacts": {
            "pipeline": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
            "metadata": str(METADATA_PATH.relative_to(PROJECT_ROOT)),
            "audit": str(AUDIT_PATH.relative_to(PROJECT_ROOT)),
            "coefficients": str(COEFFICIENTS_PATH.relative_to(PROJECT_ROOT)),
            "intercepts": str(INTERCEPTS_PATH.relative_to(PROJECT_ROOT)),
            "feature_names": str(FEATURES_PATH.relative_to(PROJECT_ROOT)),
        },
    }

    with open(
        AUDIT_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            audit,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # 11. Final report
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("STEP27 FINAL FIT COMPLETED")
    print("=" * 70)

    print(f"Participants fitted: {len(df)}")
    print(f"Encoded features: {len(feature_names)}")
    print(f"Class order: {model_classes}")

    print("\nDECISION MULTIPLIERS")
    for class_name in model_classes:
        print(
            f"{class_name}: "
            f"{THRESHOLD_MULTIPLIERS[class_name]:.2f}"
        )

    print("\nSAVED ARTIFACTS")
    for path in output_files:
        print(path)

    print("\nRELOAD VALIDATION")
    print(f"Probabilities match: {reload_probabilities_match}")
    print(f"Predictions match: {reload_predictions_match}")

    print("\nNo training-set performance is reported.")
    print("Nested cross-validation remains the evaluation evidence.")

    print("\nSTEP27 AUDIT: PASS")


if __name__ == "__main__":
    main()
