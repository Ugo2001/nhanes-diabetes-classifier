
from pathlib import Path
import pandas as pd
import pyreadstat

RAW = Path("data") / "raw"
OUTPUT_DIR = Path("data") / "processed"
OUTPUT_FILE = OUTPUT_DIR / "nhanes_reconstructed_adult_complete_lab.csv"

def read_xpt(filename, columns):
    df, _ = pyreadstat.read_xport(RAW / filename)
    return df[columns].copy()

# Load source variables
glu = read_xpt(
    "GLU_J.xpt",
    ["SEQN", "WTSAF2YR", "LBXGLU"]
)

ghb = read_xpt(
    "GHB_J.xpt",
    ["SEQN", "LBXGH"]
)

demo = read_xpt(
    "DEMO_J.xpt",
    ["SEQN", "RIDAGEYR", "RIAGENDR", "SDMVSTRA", "SDMVPSU"]
)

bmx = read_xpt(
    "BMX_J.xpt",
    ["SEQN", "BMXBMI"]
)

fast = read_xpt(
    "FASTQX_J.xpt",
    ["SEQN", "PHAFSTHR", "PHAFSTMN"]
)

diq = read_xpt(
    "DIQ_J.xpt",
    ["SEQN", "DIQ010"]
)

# Merge using GLU as the starting participant cohort
df = glu.merge(ghb, on="SEQN", how="left")
df = df.merge(demo, on="SEQN", how="left")
df = df.merge(bmx, on="SEQN", how="left")
df = df.merge(fast, on="SEQN", how="left")
df = df.merge(diq, on="SEQN", how="left")

# Apply the established final-cohort criteria
df = df.loc[
    (df["RIDAGEYR"] >= 20)
    & (df["WTSAF2YR"] > 0)
    & df["LBXGLU"].notna()
    & df["LBXGH"].notna()
].copy()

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

# Agreement and direction of disagreement
severity = {
    "Normal": 0,
    "Prediabetes": 1,
    "Diabetes": 2
}

df["A1C_Level"] = df["A1C_Class"].map(severity)
df["FPG_Level"] = df["FPG_Class"].map(severity)

df["Agreement"] = (
    df["A1C_Class"] == df["FPG_Class"]
).astype(int)

df["Disagreement"] = (
    df["Agreement"] == 0
).astype(int)

df["FPG_Higher"] = (
    df["FPG_Level"] > df["A1C_Level"]
).astype(int)

df["A1C_Higher"] = (
    df["A1C_Level"] > df["FPG_Level"]
).astype(int)

# Fasting duration
df["Fasting_Duration_Hours"] = (
    df["PHAFSTHR"] + df["PHAFSTMN"] / 60
)

# Normalized weights for descriptive calculations
df["Normalized_Weight"] = (
    df["WTSAF2YR"] / df["WTSAF2YR"].sum()
)

# Sort and export
df = df.sort_values("SEQN").reset_index(drop=True)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)

print("=" * 75)
print("RECONSTRUCTED ANALYSIS DATASET EXPORT")
print("=" * 75)

print(f"Output file: {OUTPUT_FILE}")
print(f"Participants: {len(df)}")
print(f"Unique SEQN: {df['SEQN'].nunique()}")
print(f"Positive weights: {(df['WTSAF2YR'] > 0).sum()}")
print(f"Missing HbA1c classifications: {df['A1C_Class'].isna().sum()}")
print(f"Missing FPG classifications: {df['FPG_Class'].isna().sum()}")
print(f"Missing strata: {df['SDMVSTRA'].isna().sum()}")
print(f"Missing PSU: {df['SDMVPSU'].isna().sum()}")

print("\nClassification agreement counts:")
print(df["Agreement"].value_counts().sort_index().to_string())

print("\nExport completed.")
