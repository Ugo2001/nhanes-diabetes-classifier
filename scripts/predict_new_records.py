
from pathlib import Path
import argparse
import json

import joblib
import numpy as np
import pandas as pd


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = (
    PROJECT_ROOT
    / "data"
    / "model_outputs"
    / "step27_final_logistic_regression"
)

MODEL_PATH = MODEL_DIR / "final_logistic_regression_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "final_model_metadata.json"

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

EXPECTED_CLASSES = [
    "Diabetes",
    "Normal",
    "Prediabetes",
]

EXPECTED_MULTIPLIERS = {
    "Diabetes": 3.00,
    "Normal": 1.00,
    "Prediabetes": 1.75,
}


# ============================================================
# ARGUMENTS
# ============================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Generate NHANES diabetes classification "
            "predictions using the saved Step27 model."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to input CSV containing the six predictors.",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Path where prediction results will be saved.",
    )

    return parser.parse_args()


# ============================================================
# LOAD AND VALIDATE METADATA
# ============================================================

def load_metadata():
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(
            f"Model metadata not found: {METADATA_PATH}"
        )

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if metadata.get("step") != 27:
        raise ValueError("Unexpected model step in metadata.")

    if metadata.get("model_type") != "Logistic Regression":
        raise ValueError("Unexpected model type.")

    predictors = metadata.get("predictors", {})

    if predictors.get("numeric") != NUMERIC_FEATURES:
        raise ValueError("Numeric predictor metadata mismatch.")

    if predictors.get("categorical") != CATEGORICAL_FEATURES:
        raise ValueError("Categorical predictor metadata mismatch.")

    if predictors.get("all") != FEATURES:
        raise ValueError("Full predictor metadata mismatch.")

    if metadata.get("class_order") != EXPECTED_CLASSES:
        raise ValueError("Class order metadata mismatch.")

    decision_rule = metadata.get("decision_rule", {})

    if decision_rule.get("multipliers") != EXPECTED_MULTIPLIERS:
        raise ValueError("Decision multiplier metadata mismatch.")

    return metadata


# ============================================================
# LOAD SAVED PIPELINE
# ============================================================

def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Saved model not found: {MODEL_PATH}"
        )

    # Only load a trusted local joblib artifact.
    pipeline = joblib.load(MODEL_PATH)

    if not hasattr(pipeline, "predict_proba"):
        raise TypeError("Loaded pipeline has no predict_proba method.")

    if not hasattr(pipeline, "named_steps"):
        raise TypeError("Loaded object is not the expected pipeline.")

    if "preprocessor" not in pipeline.named_steps:
        raise ValueError("Pipeline has no preprocessor step.")

    if "classifier" not in pipeline.named_steps:
        raise ValueError("Pipeline has no classifier step.")

    model_classes = [
        str(value)
        for value in pipeline.named_steps["classifier"].classes_
    ]

    if model_classes != EXPECTED_CLASSES:
        raise ValueError(
            "Saved model class order differs from expected order. "
            f"Expected: {EXPECTED_CLASSES}; "
            f"observed: {model_classes}"
        )

    return pipeline


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_input(input_path):
    input_path = Path(input_path)

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input CSV not found: {input_path}"
        )

    df = pd.read_csv(input_path)

    if df.empty:
        raise ValueError("Input CSV contains no records.")

    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(
            f"Duplicate input columns detected: {duplicates}"
        )

    missing_columns = [
        column
        for column in FEATURES
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required predictors: {missing_columns}"
        )

    X = df[FEATURES].copy()

    # Blank strings are treated as missing values.
    X = X.replace(r"^\s*$", np.nan, regex=True)

    # Numeric fields must contain valid numeric values or missing values.
    for column in NUMERIC_FEATURES:
        X[column] = pd.to_numeric(
            X[column],
            errors="raise",
        )

        observed = X[column].dropna().to_numpy(dtype=float)

        if not np.isfinite(observed).all():
            raise ValueError(
                f"Non-finite values detected in {column}."
            )

    # The saved model was trained using numeric NHANES category codes.
    # Convert category fields to numeric values while preserving missingness.
    for column in CATEGORICAL_FEATURES:
        X[column] = pd.to_numeric(
            X[column],
            errors="raise",
        )

        observed = X[column].dropna().to_numpy(dtype=float)

        if not np.isfinite(observed).all():
            raise ValueError(
                f"Non-finite category values detected in {column}."
            )

    return df, X


# ============================================================
# VALIDATE CATEGORICAL LEVELS AGAINST TRAINED ENCODER
# ============================================================

def validate_categorical_levels(pipeline, X):
    preprocessor = pipeline.named_steps["preprocessor"]

    categorical_pipeline = (
        preprocessor.named_transformers_["categorical"]
    )

    encoder = categorical_pipeline.named_steps["onehot"]

    if len(encoder.categories_) != len(CATEGORICAL_FEATURES):
        raise ValueError(
            "Unexpected number of categorical encoder features."
        )

    for index, column in enumerate(CATEGORICAL_FEATURES):
        trained_categories = encoder.categories_[index]

        observed_categories = (
            X[column].dropna().unique()
        )

        unknown_categories = [
            value
            for value in observed_categories
            if not np.any(trained_categories == value)
        ]

        if unknown_categories:
            raise ValueError(
                f"Unseen categorical values in {column}: "
                f"{unknown_categories}. "
                "Check the source coding before prediction."
            )


# ============================================================
# APPLY DECISION MULTIPLIERS
# ============================================================

def apply_decision_multipliers(probabilities, class_order):
    adjusted_scores = probabilities.copy()

    for column_index, class_name in enumerate(class_order):
        adjusted_scores[:, column_index] *= (
            EXPECTED_MULTIPLIERS[class_name]
        )

    row_totals = adjusted_scores.sum(
        axis=1,
        keepdims=True,
    )

    if (
        not np.isfinite(row_totals).all()
        or np.any(row_totals <= 0)
    ):
        raise ValueError(
            "Invalid adjusted decision-score row totals."
        )

    adjusted_scores = adjusted_scores / row_totals

    predictions = np.asarray(class_order)[
        np.argmax(adjusted_scores, axis=1)
    ]

    return adjusted_scores, predictions


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

def generate_predictions(input_path, output_path):
    metadata = load_metadata()
    pipeline = load_model()

    original_df, X = validate_input(input_path)

    validate_categorical_levels(pipeline, X)

    class_order = [
        str(value)
        for value in pipeline.named_steps["classifier"].classes_
    ]

    raw_probabilities = pipeline.predict_proba(X)

    expected_shape = (len(X), len(EXPECTED_CLASSES))

    if raw_probabilities.shape != expected_shape:
        raise ValueError(
            f"Unexpected probability dimensions: "
            f"{raw_probabilities.shape}"
        )

    if not np.isfinite(raw_probabilities).all():
        raise ValueError("Non-finite raw probabilities detected.")

    if (raw_probabilities < 0).any():
        raise ValueError("Negative raw probabilities detected.")

    if not np.allclose(
        raw_probabilities.sum(axis=1),
        1.0,
        atol=1e-8,
    ):
        raise ValueError(
            "Raw probability rows do not sum to one."
        )

    adjusted_scores, predictions = (
        apply_decision_multipliers(
            raw_probabilities,
            class_order,
        )
    )

    if not np.isfinite(adjusted_scores).all():
        raise ValueError(
            "Non-finite adjusted scores detected."
        )

    if not np.allclose(
        adjusted_scores.sum(axis=1),
        1.0,
        atol=1e-8,
    ):
        raise ValueError(
            "Adjusted score rows do not sum to one."
        )

    # Preserve original input columns and append model outputs.
    results = original_df.copy()

    for index, class_name in enumerate(class_order):
        results[f"RawProbability_{class_name}"] = (
            raw_probabilities[:, index]
        )

        results[f"AdjustedScore_{class_name}"] = (
            adjusted_scores[:, index]
        )

    results["Predicted_Class"] = predictions

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        output_path,
        index=False,
    )

    print("\nPREDICTION COMPLETED")
    print(f"Input records: {len(results)}")
    print(f"Output file: {output_path}")
    print(f"Model: {metadata['model_type']}")
    print(f"Class order: {class_order}")
    print("\nPredicted class counts:")
    print(results["Predicted_Class"].value_counts())


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    arguments = parse_arguments()

    generate_predictions(
        arguments.input,
        arguments.output,
    )
