
from pathlib import Path
import pandas as pd
import pyreadstat

RAW = Path("data") / "raw"

def read_xpt(filename, columns):
    df, _ = pyreadstat.read_xport(RAW / filename)
    return df[columns].copy()

# GLU is the starting cohort
glu = read_xpt(
    "GLU_J.xpt",
    ["SEQN", "WTSAF2YR", "LBXGLU"]
)

ghb = read_xpt("GHB_J.xpt", ["SEQN", "LBXGH"])

demo = read_xpt(
    "DEMO_J.xpt",
    ["SEQN", "RIDAGEYR", "RIAGENDR", "SDMVSTRA", "SDMVPSU"]
)

bmx = read_xpt("BMX_J.xpt", ["SEQN", "BMXBMI"])

fast = read_xpt(
    "FASTQX_J.xpt",
    ["SEQN", "PHAFSTHR", "PHAFSTMN"]
)

diq = read_xpt("DIQ_J.xpt", ["SEQN", "DIQ010"])

# Merge all datasets onto the GLU participant cohort
df = glu.merge(ghb, on="SEQN", how="left")
df = df.merge(demo, on="SEQN", how="left")
df = df.merge(bmx, on="SEQN", how="left")
df = df.merge(fast, on="SEQN", how="left")
df = df.merge(diq, on="SEQN", how="left")

print("=" * 85)
print("MERGED FASTING-LABORATORY COHORT AUDIT")
print("=" * 85)

print(f"\nMerged participant count: {len(df)}")
print(f"Unique participants: {df['SEQN'].nunique()}")

print("\nVARIABLE MISSINGNESS")
print("-" * 85)

variables = [
    "WTSAF2YR",
    "LBXGLU",
    "LBXGH",
    "RIDAGEYR",
    "RIAGENDR",
    "SDMVSTRA",
    "SDMVPSU",
    "BMXBMI",
    "PHAFSTHR",
    "PHAFSTMN",
    "DIQ010",
]

for col in variables:
    missing = int(df[col].isna().sum())
    valid = len(df) - missing
    percentage = missing / len(df) * 100

    print(
        f"{col:<12} Valid: {valid:>5} | "
        f"Missing: {missing:>5} | "
        f"Missing %: {percentage:>6.2f}%"
    )

print("\nSAMPLE FLOW")
print("-" * 85)

stages = {
    "Starting GLU participants": pd.Series(True, index=df.index),
    "Positive fasting weights": df["WTSAF2YR"] > 0,
    "Available fasting glucose": df["LBXGLU"].notna(),
    "Available HbA1c": df["LBXGH"].notna(),
    "Both laboratory results": (
        df["LBXGLU"].notna() & df["LBXGH"].notna()
    ),
    "Adults aged 20 or older": (
        df["RIDAGEYR"] >= 20
    ),
    "Adults with both laboratory results and positive weights": (
        (df["RIDAGEYR"] >= 20)
        & (df["WTSAF2YR"] > 0)
        & df["LBXGLU"].notna()
        & df["LBXGH"].notna()
    ),
}

for label, condition in stages.items():
    print(f"{label:<65} {int(condition.sum()):>6}")

adult_complete = (
    (df["RIDAGEYR"] >= 20)
    & (df["WTSAF2YR"] > 0)
    & df["LBXGLU"].notna()
    & df["LBXGH"].notna()
)

print("\nFINAL ADULT COMPLETE-LAB GROUP")
print("-" * 85)

final = df.loc[adult_complete].copy()

print(f"Participants: {len(final)}")
print(f"Missing BMI: {final['BMXBMI'].isna().sum()}")
print(f"Missing fasting hours: {final['PHAFSTHR'].isna().sum()}")
print(f"Missing fasting minutes: {final['PHAFSTMN'].isna().sum()}")
print(f"Missing strata: {final['SDMVSTRA'].isna().sum()}")
print(f"Missing PSU: {final['SDMVPSU'].isna().sum()}")

print("\nFASTING DURATION")
print("-" * 85)

duration_available = (
    final["PHAFSTHR"].notna()
    & final["PHAFSTMN"].notna()
)

print(f"Available duration: {int(duration_available.sum())}")
print(f"Missing duration: {int((~duration_available).sum())}")

print("\nDIQ010 RESPONSE CODES")
print("-" * 85)
print(final["DIQ010"].value_counts(dropna=False).sort_index())

print("\nAUDIT COMPLETED")
