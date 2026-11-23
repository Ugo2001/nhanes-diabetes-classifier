
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nhanes_modeling_predictor_base_v2.csv"
)

FOLDS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nhanes_constrained_folds.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nhanes_primary_modeling_cohort.csv"
)


# ---------------------------------------------------------
# LOAD SOURCE DATA
# ---------------------------------------------------------

source = pd.read_csv(SOURCE_PATH)
folds = pd.read_csv(FOLDS_PATH)

required_source_columns = [
    "SEQN",
    "A1C_Class",
    "RIAGENDR",
    "RIDAGEYR",
    "RIDRETH1",
    "DMDEDUC2",
    "DMDMARTL",
    "BMXBMI",
    "WTSAF2YR",
    "SDMVSTRA",
    "SDMVPSU",
]

required_fold_columns = ["SEQN", "Fold"]

missing_source = sorted(
    set(required_source_columns) - set(source.columns)
)

missing_folds = sorted(
    set(required_fold_columns) - set(folds.columns)
)

if missing_source:
    raise ValueError(
        f"Missing source columns: {missing_source}"
    )

if missing_folds:
    raise ValueError(
        f"Missing fold columns: {missing_folds}"
    )


# ---------------------------------------------------------
# IDENTIFIER AND FOLD VALIDATION
# ---------------------------------------------------------

if source["SEQN"].duplicated().any():
    raise ValueError("Duplicate SEQN values in source dataset.")

if folds["SEQN"].duplicated().any():
    raise ValueError("Duplicate SEQN values in fold dataset.")

if set(source["SEQN"]) != set(folds["SEQN"]):
    raise ValueError(
        "Source and fold datasets contain different SEQN sets."
    )

data = source.merge(
    folds[["SEQN", "Fold"]],
    on="SEQN",
    how="left",
    validate="one_to_one",
)

if data["Fold"].isna().any():
    raise ValueError("Some participants have no fold assignment.")


# ---------------------------------------------------------
# PRIMARY COMPLETE-CASE COHORT
# ---------------------------------------------------------

primary = data.loc[
    data["BMXBMI"].notna()
    & data["DMDEDUC2"].notna()
    & data["DMDEDUC2"].ne(9)
].copy()


# ---------------------------------------------------------
# CONSTRUCT PSU IDENTIFIER
# ---------------------------------------------------------

primary["PSU_Group"] = (
    primary["SDMVSTRA"].astype(int).astype(str)
    + "_"
    + primary["SDMVPSU"].astype(int).astype(str)
)


# ---------------------------------------------------------
# SELECT FINAL COLUMNS
# ---------------------------------------------------------

final_columns = [
    "SEQN",
    "Fold",
    "A1C_Class",
    "RIDAGEYR",
    "RIAGENDR",
    "RIDRETH1",
    "DMDEDUC2",
    "DMDMARTL",
    "BMXBMI",
    "WTSAF2YR",
    "SDMVSTRA",
    "SDMVPSU",
    "PSU_Group",
]

primary = primary[final_columns].copy()


# ---------------------------------------------------------
# ASSERT EXPECTED COHORT STRUCTURE
# ---------------------------------------------------------

expected_class_counts = {
    "Normal": 1219,
    "Prediabetes": 693,
    "Diabetes": 342,
}

if len(primary) != 2254:
    raise ValueError(
        f"Expected 2254 participants; found {len(primary)}."
    )

if primary["SEQN"].nunique() != 2254:
    raise ValueError("Primary cohort contains duplicate participants.")

if primary["A1C_Class"].value_counts().to_dict() != expected_class_counts:
    raise ValueError(
        "Primary target-class counts do not match expected counts."
    )

if primary["PSU_Group"].nunique() != 30:
    raise ValueError("Expected all 30 PSUs in primary cohort.")

if primary["SDMVSTRA"].nunique() != 15:
    raise ValueError("Expected all 15 strata in primary cohort.")

if primary["Fold"].nunique() != 5:
    raise ValueError("Expected five validation folds.")

if primary.isna().any().any():
    missing = primary.isna().sum()
    raise ValueError(
        "Missing values found in frozen cohort:\n"
        + missing[missing > 0].to_string()
    )


# ---------------------------------------------------------
# SAVE FROZEN COHORT
# ---------------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

primary.to_csv(
    OUTPUT_PATH,
    index=False,
)


# ---------------------------------------------------------
# REPORT
# ---------------------------------------------------------

print("=" * 60)
print("PRIMARY MODELLING COHORT FROZEN")
print("=" * 60)

print(f"\nOutput: {OUTPUT_PATH}")
print(f"Participants: {len(primary)}")
print(f"Unique participants: {primary['SEQN'].nunique()}")
print(f"PSUs: {primary['PSU_Group'].nunique()}")
print(f"Strata: {primary['SDMVSTRA'].nunique()}")
print(f"Folds: {primary['Fold'].nunique()}")

print("\nTARGET CLASS COUNTS")
print(primary["A1C_Class"].value_counts().to_string())

print("\nFOLD PARTICIPANT COUNTS")
print(primary["Fold"].value_counts().sort_index().to_string())

print("\nCLASS COUNTS BY FOLD")
print(
    pd.crosstab(
        primary["Fold"],
        primary["A1C_Class"],
    ).to_string()
)

print("\nMISSING VALUES")
print(primary.isna().sum().to_string())

print("\nFINAL COLUMN LIST")
print(primary.columns.tolist())

print("\nSTATUS: ALL ASSERTIONS PASSED")
