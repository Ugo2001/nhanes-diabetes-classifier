
import json
import math
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_DIR = (
    PROJECT_ROOT
    / "data"
    / "model_outputs"
    / "step27_final_logistic_regression"
)

MODEL_PATH = MODEL_DIR / "final_logistic_regression_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "final_model_metadata.json"


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Diabetes Classification Research Demo",
    page_icon="🩺",
    layout="centered"
)

st.title("Diabetes Classification")
st.caption("NHANES 2017–2018 | Experimental research demonstration")

st.warning(
    "RESEARCH USE ONLY: This application is an experimental "
    "machine-learning demonstration. It is not a medical device, "
    "does not provide a medical diagnosis, and must not be used "
    "to make treatment decisions."
)

st.markdown(
    """
    Enter the participant characteristics below to see how the
    research model classifies the supplied information.

    No laboratory results are required by this model.
    """
)


# --------------------------------------------------
# LOAD MODEL AND METADATA
# --------------------------------------------------

@st.cache_resource
def load_model_and_metadata(model_path, metadata_path):

    model = joblib.load(model_path)

    with open(metadata_path, "r", encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)

    return model, metadata


try:
    model, metadata = load_model_and_metadata(
        str(MODEL_PATH),
        str(METADATA_PATH)
    )

except Exception as error:
    st.error(
        "Unable to load the saved model and its metadata. "
        f"Details: {error}"
    )
    st.stop()


# --------------------------------------------------
# MODEL CONFIGURATION FROM METADATA
# --------------------------------------------------

try:
    EXPECTED_CLASSES = metadata["class_order"]

    DECISION_MULTIPLIERS = (
        metadata["decision_rule"]["multipliers"]
    )

    if not isinstance(EXPECTED_CLASSES, list) or not EXPECTED_CLASSES:
        raise ValueError(
            "Metadata class_order must be a non-empty list."
        )

    if len(EXPECTED_CLASSES) != len(set(EXPECTED_CLASSES)):
        raise ValueError(
            "Metadata class_order contains duplicate classes."
        )

    if not isinstance(DECISION_MULTIPLIERS, dict):
        raise ValueError(
            "Metadata decision multipliers must be a dictionary."
        )

    if set(DECISION_MULTIPLIERS) != set(EXPECTED_CLASSES):
        raise ValueError(
            "The metadata must contain exactly one decision "
            "multiplier for every model class."
        )

    validated_multipliers = {}

    for class_name in EXPECTED_CLASSES:

        multiplier = DECISION_MULTIPLIERS[class_name]

        if isinstance(multiplier, bool):
            raise ValueError(
                f"Invalid decision multiplier for {class_name}."
            )

        multiplier = float(multiplier)

        if not math.isfinite(multiplier) or multiplier <= 0:
            raise ValueError(
                f"Decision multiplier for {class_name} "
                "must be a finite positive number."
            )

        validated_multipliers[class_name] = multiplier

    DECISION_MULTIPLIERS = validated_multipliers

    ACTUAL_CLASSES = list(
        model.named_steps["classifier"].classes_
    )

    if ACTUAL_CLASSES != EXPECTED_CLASSES:
        raise ValueError(
            "The loaded model class order does not match "
            "the class order recorded in its metadata. "
            f"Model: {ACTUAL_CLASSES}; "
            f"Metadata: {EXPECTED_CLASSES}"
        )

except Exception as error:
    st.error(
        "The model configuration is invalid or inconsistent. "
        f"Details: {error}"
    )
    st.stop()


# --------------------------------------------------
# USER INPUT FORM
# --------------------------------------------------

st.subheader("Participant information")

with st.form("prediction_form"):

    age = st.number_input(
        "Age (years)",
        min_value=20,
        max_value=80,
        value=35,
        step=1,
        help="The NHANES dataset top-codes age at 80. "
             "An entered age of 80 represents 80 years and above."
    )

    sex_label = st.selectbox(
        "Sex",
        ["Male", "Female"]
    )

    sex_code = {
        "Male": 1,
        "Female": 2
    }[sex_label]

    race_options = {
        "Mexican American": 1,
        "Other Hispanic": 2,
        "Non-Hispanic White": 3,
        "Non-Hispanic Black": 4,
        "Other Race - Including Multi-Racial": 5
    }

    race_label = st.selectbox(
        "Race / Ethnicity",
        list(race_options.keys())
    )

    education_options = {
        "Less than 9th grade": 1,
        "9th–11th grade (including 12th grade without diploma)": 2,
        "High school graduate / GED": 3,
        "Some college or associate degree": 4,
        "College graduate or above": 5
    }

    education_label = st.selectbox(
        "Education level",
        list(education_options.keys())
    )

    marital_options = {
        "Married": 1,
        "Widowed": 2,
        "Divorced": 3,
        "Separated": 4,
        "Never married": 5,
        "Living with partner": 6
    }

    marital_label = st.selectbox(
        "Marital status",
        list(marital_options.keys())
    )

    bmi = st.number_input(
        "Body Mass Index (BMI)",
        min_value=0.1,
        max_value=150.0,
        value=25.0,
        step=0.1,
        format="%.1f",
        help="Enter BMI in kg/m². Do not enter weight or height separately."
    )

    submitted = st.form_submit_button(
        "Generate classification",
        type="primary",
        use_container_width=True
    )


# --------------------------------------------------
# GENERATE PREDICTION
# --------------------------------------------------

if submitted:

    input_data = pd.DataFrame(
        [{
            "RIDAGEYR": float(age),
            "BMXBMI": float(bmi),
            "RIAGENDR": float(sex_code),
            "RIDRETH1": float(race_options[race_label]),
            "DMDEDUC2": float(
                education_options[education_label]
            ),
            "DMDMARTL": float(
                marital_options[marital_label]
            )
        }]
    )

    try:
        raw_probabilities = model.predict_proba(input_data)[0]

        probability_results = dict(
            zip(ACTUAL_CLASSES, raw_probabilities)
        )

        adjusted_scores = {
            class_name:
                probability_results[class_name]
                * DECISION_MULTIPLIERS[class_name]
            for class_name in ACTUAL_CLASSES
        }

        predicted_class = max(
            adjusted_scores,
            key=adjusted_scores.get
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")
        st.stop()

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    st.divider()
    st.subheader("Classification results")

    st.markdown("**Adjusted model classification**")

    if predicted_class == "Diabetes":
        st.error(f"Predicted class: {predicted_class}")
    elif predicted_class == "Prediabetes":
        st.warning(f"Predicted class: {predicted_class}")
    else:
        st.success(f"Predicted class: {predicted_class}")

    st.markdown("**Raw model probability estimates**")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Diabetes",
        f"{probability_results['Diabetes']:.1%}"
    )

    col2.metric(
        "Normal",
        f"{probability_results['Normal']:.1%}"
    )

    col3.metric(
        "Prediabetes",
        f"{probability_results['Prediabetes']:.1%}"
    )

    probability_table = pd.DataFrame({
        "Class": ACTUAL_CLASSES,
        "Raw model probability": [
            probability_results[c]
            for c in ACTUAL_CLASSES
        ],
        "Decision multiplier": [
            DECISION_MULTIPLIERS[c]
            for c in ACTUAL_CLASSES
        ],
        "Adjusted decision score": [
            adjusted_scores[c]
            for c in ACTUAL_CLASSES
        ]
    })

    st.markdown("**Probability distribution**")

    chart_data = pd.DataFrame(
        {
            "Raw model probability": [
                probability_results[c]
                for c in ACTUAL_CLASSES
            ]
        },
        index=ACTUAL_CLASSES
    )

    st.bar_chart(chart_data)

    with st.expander("View detailed model output"):
        st.dataframe(
            probability_table,
            hide_index=True,
            use_container_width=True
        )

    multiplier_caption = ", ".join(
        f"{class_name} = {DECISION_MULTIPLIERS[class_name]:.2f}"
        for class_name in ACTUAL_CLASSES
    )

    st.caption(
        "The adjusted classification uses the research decision "
        f"multipliers: {multiplier_caption}."
    )

    st.info(
        "The adjusted decision scores are not calibrated "
        "probabilities. The raw probability estimates are also "
        "not established as clinically calibrated."
    )

    st.markdown("**Important interpretation**")

    st.write(
        "This result reflects the output of a model trained on "
        "NHANES 2017–2018 data. Its performance on independent "
        "populations, including Nigerian populations, has not "
        "been established."
    )

    st.write(
        "A model prediction cannot confirm or rule out diabetes. "
        "Clinical assessment and appropriate laboratory testing "
        "are required for diagnosis."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Research prototype | Logistic Regression | "
    "NHANES 2017–2018"
)

st.caption(
    "This prototype does not intentionally save submitted "
    "participant information to a database."
)
