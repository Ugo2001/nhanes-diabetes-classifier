
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# STEP 7: AGE AND BMI DESCRIPTIVE ANALYSIS
# RECONSTRUCTED SCRIPT — NOT THE ORIGINAL SOURCE
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nhanes_reconstructed_fasting_design_base.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results"

AGE_SUMMARY_FILE = OUTPUT_DIR / "step7_age_summary.csv"
AGE_GROUP_FILE = OUTPUT_DIR / "step7_age_group_distribution.csv"
BMI_SUMMARY_FILE = OUTPUT_DIR / "step7_bmi_summary.csv"
BMI_CATEGORY_FILE = OUTPUT_DIR / "step7_bmi_category_distribution.csv"


# ============================================================
# LOAD DATA
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Required input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "SEQN",
    "RIDAGEYR",
    "BMXBMI",
    "Analytical_Domain",
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# VALIDATE SOURCE DATA
# ============================================================

if df["SEQN"].isna().any():
    raise ValueError("SEQN contains missing values.")

if df["SEQN"].duplicated().any():
    raise ValueError("Duplicate SEQN values detected.")

if len(df) != 2711:
    raise ValueError(
        f"Expected 2711 design-base records; found {len(df)}."
    )

domain = df.loc[
    df["Analytical_Domain"] == 1
].copy()

if len(domain) != 2292:
    raise ValueError(
        f"Expected 2292 analytical-domain records; "
        f"found {len(domain)}."
    )

if domain["RIDAGEYR"].isna().any():
    raise ValueError(
        "Age is missing within the analytical domain."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# AGE DESCRIPTIVE SUMMARY
# ============================================================

age = domain["RIDAGEYR"]

age_summary = pd.DataFrame(
    {
        "Variable": ["RIDAGEYR"],
        "N": [age.count()],
        "Missing": [age.isna().sum()],
        "Mean": [age.mean()],
        "SD": [age.std()],
        "Minimum": [age.min()],
        "25th_Percentile": [age.quantile(0.25)],
        "Median": [age.median()],
        "75th_Percentile": [age.quantile(0.75)],
        "Maximum": [age.max()],
    }
)

domain["Age_Group"] = pd.cut(
    domain["RIDAGEYR"],
    bins=[20, 40, 60, np.inf],
    right=False,
    labels=["20-39", "40-59", "60+"],
)

if domain["Age_Group"].isna().any():
    raise ValueError(
        "Unexpected missing age-group assignment."
    )

age_group_counts = (
    domain["Age_Group"]
    .value_counts(sort=False)
    .rename_axis("Age_Group")
    .reset_index(name="Unweighted_N")
)

age_group_counts["Percentage"] = (
    age_group_counts["Unweighted_N"]
    / len(domain)
    * 100
)


# ============================================================
# BMI DESCRIPTIVE SUMMARY
# ============================================================

bmi = domain["BMXBMI"]

bmi_summary = pd.DataFrame(
    {
        "Variable": ["BMXBMI"],
        "N": [bmi.count()],
        "Missing": [bmi.isna().sum()],
        "Mean": [bmi.mean()],
        "SD": [bmi.std()],
        "Minimum": [bmi.min()],
        "25th_Percentile": [bmi.quantile(0.25)],
        "Median": [bmi.median()],
        "75th_Percentile": [bmi.quantile(0.75)],
        "Maximum": [bmi.max()],
    }
)

domain["BMI_Category"] = pd.cut(
    domain["BMXBMI"],
    bins=[-np.inf, 18.5, 25, 30, np.inf],
    right=False,
    labels=[
        "Underweight",
        "Normal weight",
        "Overweight",
        "Obesity",
    ],
)

bmi_observed = domain.loc[
    domain["BMI_Category"].notna()
].copy()

bmi_category_counts = (
    bmi_observed["BMI_Category"]
    .value_counts(sort=False)
    .rename_axis("BMI_Category")
    .reset_index(name="Unweighted_N")
)

bmi_category_counts["Percentage"] = (
    bmi_category_counts["Unweighted_N"]
    / len(bmi_observed)
    * 100
)


# ============================================================
# VALIDATION
# ============================================================

assert age_group_counts["Unweighted_N"].sum() == 2292

assert bmi_category_counts["Unweighted_N"].sum() == 2255

assert bmi.isna().sum() == 37

assert (
    age_group_counts["Age_Group"].tolist()
    == ["20-39", "40-59", "60+"]
)

assert (
    bmi_category_counts["BMI_Category"].tolist()
    == [
        "Underweight",
        "Normal weight",
        "Overweight",
        "Obesity",
    ]
)


# ============================================================
# SAVE OUTPUTS
# ============================================================

age_summary.to_csv(AGE_SUMMARY_FILE, index=False)
age_group_counts.to_csv(AGE_GROUP_FILE, index=False)
bmi_summary.to_csv(BMI_SUMMARY_FILE, index=False)
bmi_category_counts.to_csv(BMI_CATEGORY_FILE, index=False)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\nSTEP 7: AGE AND BMI DESCRIPTIVE ANALYSIS")
print("=" * 55)

print("\nANALYTICAL SAMPLE")
print("-----------------")
print("Design-base records:", len(df))
print("Analytical-domain records:", len(domain))

print("\nAGE SUMMARY")
print("-----------")
print(age_summary.to_string(index=False))

print("\nAGE GROUP DISTRIBUTION")
print("----------------------")
print(age_group_counts.to_string(index=False))

print("\nBMI SUMMARY")
print("-----------")
print(bmi_summary.to_string(index=False))

print("\nBMI CATEGORY DISTRIBUTION")
print("-------------------------")
print(bmi_category_counts.to_string(index=False))

print("\nMISSING BMI")
print("-----------")
print("Missing BMI records:", bmi.isna().sum())
print("Observed BMI records:", bmi.count())

print("\nOUTPUT FILES")
print("------------")
print(AGE_SUMMARY_FILE)
print(AGE_GROUP_FILE)
print(BMI_SUMMARY_FILE)
print(BMI_CATEGORY_FILE)

print("\nSTEP 7 RECONSTRUCTION COMPLETED SUCCESSFULLY")
