
from pathlib import Path
import pandas as pd
import pyreadstat

RAW = Path("data") / "raw"

def read(filename, columns):
    df, _ = pyreadstat.read_xport(RAW / filename)
    return df[columns].copy()

glu = read("GLU_J.xpt", ["SEQN", "WTSAF2YR", "LBXGLU"])
ghb = read("GHB_J.xpt", ["SEQN", "LBXGH"])
demo = read("DEMO_J.xpt", ["SEQN", "RIDAGEYR"])
fast = read("FASTQX_J.xpt", ["SEQN", "PHAFSTHR", "PHAFSTMN"])

df = glu.merge(ghb, on="SEQN", how="left")
df = df.merge(demo, on="SEQN", how="left")
df = df.merge(fast, on="SEQN", how="left")

final = df.loc[
    (df["RIDAGEYR"] >= 20)
    & (df["WTSAF2YR"] > 0)
    & df["LBXGLU"].notna()
    & df["LBXGH"].notna()
].copy()

final["Fasting_Duration_Hours"] = (
    final["PHAFSTHR"] + final["PHAFSTMN"] / 60
)

print("=" * 75)
print("RECONSTRUCTED FASTING WEIGHT AND DURATION VALIDATION")
print("=" * 75)

print(f"\nFinal participants: {len(final)}")
print(f"Positive weights: {(final['WTSAF2YR'] > 0).sum()}")
print(f"Non-positive weights: {(final['WTSAF2YR'] <= 0).sum()}")

print("\nRAW FASTING WEIGHT")
print(final["WTSAF2YR"].describe().to_string())

print("\nNORMALIZED FASTING WEIGHT")
normalized = final["WTSAF2YR"] / final["WTSAF2YR"].sum()
print(f"Weight sum: {normalized.sum():.12f}")
print(f"Weight mean: {normalized.mean():.12f}")
print(f"Minimum: {normalized.min():.12f}")
print(f"Maximum: {normalized.max():.12f}")

print("\nFASTING DURATION")
print(final["Fasting_Duration_Hours"].describe().to_string())

print("\nFASTING DURATION VALIDATION")
duration = final["Fasting_Duration_Hours"]

print(f"Missing: {duration.isna().sum()}")
print(f"Below 8 hours: {(duration < 8).sum()}")
print(f"8 to less than 24 hours: {((duration >= 8) & (duration < 24)).sum()}")
print(f"24 hours or more: {(duration >= 24).sum()}")

print("\nAUDIT COMPLETED")
