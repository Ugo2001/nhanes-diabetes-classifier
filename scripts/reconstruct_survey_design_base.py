
from pathlib import Path
import pandas as pd
import pyreadstat

RAW = Path("data") / "raw"
OUTPUT_DIR = Path("data") / "processed"
OUTPUT_FILE = OUTPUT_DIR / "nhanes_reconstructed_fasting_design_base.csv"


def read_xpt(filename, columns):
    df, _ = pyreadstat.read_xport(RAW / filename)

    if df["SEQN"].isna().any():
        raise ValueError(f"{filename}: missing SEQN detected.")

    if df["SEQN"].duplicated().any():
        raise ValueError(f"{filename}: duplicate SEQN detected.")

    return df[columns].copy()


# Load source variables
glu = read_xpt("GLU_J.xpt", ["SEQN", "WTSAF2YR", "LBXGLU"])
ghb = read_xpt("GHB_J.xpt", ["SEQN", "LBXGH"])
demo = read_xpt(
    "DEMO_J.xpt",
    ["SEQN", "RIDAGEYR", "RIAGENDR", "SDMVSTRA", "SDMVPSU"]
)
bmx = read_xpt("BMX_J.xpt", ["SEQN", "BMXBMI"])
fast = read_xpt("FASTQX_J.xpt", ["SEQN", "PHAFSTHR", "PHAFSTMN"])
diq = read_xpt("DIQ_J.xpt", ["SEQN", "DIQ010"])


# Merge using GLU as the starting cohort
df = glu.merge(ghb, on="SEQN", how="left", validate="one_to_one")
df = df.merge(demo, on="SEQN", how="left", validate="one_to_one")
df = df.merge(bmx, on="SEQN", how="left", validate="one_to_one")
df = df.merge(fast, on="SEQN", how="left", validate="one_to_one")
df = df.merge(diq, on="SEQN", how="left", validate="one_to_one")


# Retain all positive fasting-weight participants
df = df.loc[
    df["WTSAF2YR"].notna() & (df["WTSAF2YR"] > 0)
].copy()


# Define the analytical domain
df["Analytical_Domain"] = (
    (df["RIDAGEYR"] >= 20)
    & df["LBXGLU"].notna()
    & df["LBXGH"].notna()
).astype(int)


# Laboratory classifications
df["A1C_Class"] = pd.cut(
    df["LBXGH"],
    bins=[-float("inf"), 5.7, 6.5, float("inf")],
    labels=["Normal", "Prediabetes", "Diabetes"],
    right=False
).astype("object")

df["FPG_Class"] = pd.cut(
    df["LBXGLU"],
    bins=[-float("inf"), 100, 126, float("inf")],
    labels=["Normal", "Prediabetes", "Diabetes"],
    right=False
).astype("object")


# Severity coding
severity = {
    "Normal": 0,
    "Prediabetes": 1,
    "Diabetes": 2
}

df["A1C_Level"] = df["A1C_Class"].map(severity)
df["FPG_Level"] = df["FPG_Class"].map(severity)


# Initialize outcomes as missing outside the analytical domain
outcome_columns = [
    "Agreement",
    "Disagreement",
    "FPG_Higher",
    "A1C_Higher"
]

for column in outcome_columns:
    df[column] = pd.Series(pd.NA, index=df.index, dtype="Int64")


# Calculate outcomes within the analytical domain
domain = df["Analytical_Domain"].eq(1)

df.loc[domain, "Agreement"] = (
    df.loc[domain, "A1C_Class"]
    == df.loc[domain, "FPG_Class"]
).astype(int)

df.loc[domain, "Disagreement"] = (
    df.loc[domain, "Agreement"] == 0
).astype(int)

df.loc[domain, "FPG_Higher"] = (
    df.loc[domain, "FPG_Level"]
    > df.loc[domain, "A1C_Level"]
).astype(int)

df.loc[domain, "A1C_Higher"] = (
    df.loc[domain, "A1C_Level"]
    > df.loc[domain, "FPG_Level"]
).astype(int)


# Fasting duration
df["Fasting_Duration_Hours"] = (
    df["PHAFSTHR"] + df["PHAFSTMN"] / 60
)


# Sort and reset index
df = df.sort_values("SEQN").reset_index(drop=True)


# Validate
if df["SEQN"].duplicated().any():
    raise ValueError("Duplicate SEQN detected after merging.")

if df["WTSAF2YR"].isna().any() or (df["WTSAF2YR"] <= 0).any():
    raise ValueError("Invalid fasting subsample weights detected.")

if df["SDMVSTRA"].isna().any() or df["SDMVPSU"].isna().any():
    raise ValueError("Missing survey design variables detected.")

if len(df) != 2711:
    raise ValueError(f"Expected 2711 participants; found {len(df)}.")

if df["Analytical_Domain"].sum() != 2292:
    raise ValueError("Expected 2292 analytical-domain participants.")

# Recalculate domain selection after index reset
domain = df["Analytical_Domain"].eq(1)

if df.loc[domain, outcome_columns].isna().any().any():
    raise ValueError("Missing analytical outcomes within the domain.")

if df.loc[~domain, outcome_columns].notna().any().any():
    raise ValueError("Outcomes unexpectedly populated outside the domain.")


# Export
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)


# Report
print("=" * 70)
print("RECONSTRUCTED FASTING SURVEY-DESIGN BASE")
print("=" * 70)

print(f"Output file: {OUTPUT_FILE}")
print(f"Design-base participants: {len(df)}")
print(f"Unique SEQN: {df['SEQN'].nunique()}")
print(f"Positive fasting weights: {(df['WTSAF2YR'] > 0).sum()}")
print(f"Analytical-domain participants: {domain.sum()}")
print(f"Outside-domain participants: {(~domain).sum()}")
print(f"Survey strata: {df['SDMVSTRA'].nunique()}")
print(
    "Stratum-PSU combinations:",
    df[["SDMVSTRA", "SDMVPSU"]].drop_duplicates().shape[0]
)

print("\nAnalytical-domain outcome counts:")
for column in outcome_columns:
    print(f"\n{column}:")
    print(
        df.loc[domain, column]
        .value_counts()
        .sort_index()
        .to_string()
    )

print("\nMissing laboratory results in design base:")
print(f"HbA1c: {df['LBXGH'].isna().sum()}")
print(f"FPG: {df['LBXGLU'].isna().sum()}")

print("\nExport completed successfully.")
