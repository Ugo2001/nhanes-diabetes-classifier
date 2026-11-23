
from pathlib import Path
import pandas as pd
import pyreadstat

RAW = Path("data") / "raw"

def read(filename, columns):
    df, _ = pyreadstat.read_xport(RAW / filename)
    return df[columns].copy()

# Load the source variables
glu = read(
    "GLU_J.xpt",
    ["SEQN", "WTSAF2YR", "LBXGLU"]
)

ghb = read("GHB_J.xpt", ["SEQN", "LBXGH"])
demo = read("DEMO_J.xpt", ["SEQN", "RIDAGEYR"])

# Reconstruct the established cohort
df = glu.merge(ghb, on="SEQN", how="left")
df = df.merge(demo, on="SEQN", how="left")

df = df.loc[
    (df["RIDAGEYR"] >= 20)
    & (df["WTSAF2YR"] > 0)
    & df["LBXGLU"].notna()
    & df["LBXGH"].notna()
].copy()

# Apply the historical classification thresholds
def classify_hba1c(value):
    if value < 5.7:
        return "Normal"
    elif value < 6.5:
        return "Prediabetes"
    return "Diabetes"

def classify_fpg(value):
    if value < 100:
        return "Normal"
    elif value < 126:
        return "Prediabetes"
    return "Diabetes"

df["A1C_Class"] = df["LBXGH"].apply(classify_hba1c)
df["FPG_Class"] = df["LBXGLU"].apply(classify_fpg)

# Classification agreement and direction
df["Agreement"] = df["A1C_Class"] == df["FPG_Class"]

severity = {
    "Normal": 0,
    "Prediabetes": 1,
    "Diabetes": 2,
}

df["A1C_Level"] = df["A1C_Class"].map(severity)
df["FPG_Level"] = df["FPG_Class"].map(severity)

df["Disagreement_Type"] = "Agreement"
df.loc[
    df["FPG_Level"] > df["A1C_Level"],
    "Disagreement_Type"
] = "FPG_Higher"

df.loc[
    df["A1C_Level"] > df["FPG_Level"],
    "Disagreement_Type"
] = "A1C_Higher"

# Normalize the fasting weights for weighted proportions
df["Normalized_Weight"] = (
    df["WTSAF2YR"] / df["WTSAF2YR"].sum()
)

print("=" * 85)
print("RECONSTRUCTED LABORATORY CLASSIFICATION AUDIT")
print("=" * 85)

print(f"\nFinal cohort: {len(df)}")

print("\nHbA1c CLASSIFICATION COUNTS")
print("-" * 85)
print(df["A1C_Class"].value_counts().reindex(
    ["Normal", "Prediabetes", "Diabetes"]
).to_string())

print("\nFPG CLASSIFICATION COUNTS")
print("-" * 85)
print(df["FPG_Class"].value_counts().reindex(
    ["Normal", "Prediabetes", "Diabetes"]
).to_string())

print("\nCROSS-TABULATION: HbA1c ROWS / FPG COLUMNS")
print("-" * 85)

cross_tab = pd.crosstab(
    df["A1C_Class"],
    df["FPG_Class"]
).reindex(
    index=["Normal", "Prediabetes", "Diabetes"],
    columns=["Normal", "Prediabetes", "Diabetes"],
    fill_value=0
)

print(cross_tab.to_string())

print("\nAGREEMENT")
print("-" * 85)

agreement = int(df["Agreement"].sum())
disagreement = int((~df["Agreement"]).sum())

print(f"Agreement: {agreement}")
print(f"Disagreement: {disagreement}")
print(f"Unweighted agreement: {agreement / len(df):.6f}")
print(f"Unweighted disagreement: {disagreement / len(df):.6f}")

print("\nDIRECTIONAL DISAGREEMENT")
print("-" * 85)

direction_counts = df["Disagreement_Type"].value_counts()

for category in ["Agreement", "FPG_Higher", "A1C_Higher"]:
    count = int(direction_counts.get(category, 0))
    print(
        f"{category:<15} Count: {count:>5} | "
        f"Proportion: {count / len(df):.6f}"
    )

print("\nWEIGHTED CLASSIFICATION AGREEMENT")
print("-" * 85)

for category in ["Agreement", "FPG_Higher", "A1C_Higher"]:
    weighted = df.loc[
        df["Disagreement_Type"] == category,
        "Normalized_Weight"
    ].sum()

    print(f"{category:<15} {weighted:.8f}")

print("\nHISTORICAL BENCHMARK COMPARISON")
print("-" * 85)

historical = {
    "A1C_Normal": 1237,
    "A1C_Prediabetes": 706,
    "A1C_Diabetes": 349,
    "FPG_Normal": 792,
    "FPG_Prediabetes": 1122,
    "FPG_Diabetes": 378,
    "Agreement": 1410,
    "Disagreement": 882,
    "FPG_Higher": 671,
    "A1C_Higher": 211,
}

reconstructed = {
    "A1C_Normal": int((df["A1C_Class"] == "Normal").sum()),
    "A1C_Prediabetes": int((df["A1C_Class"] == "Prediabetes").sum()),
    "A1C_Diabetes": int((df["A1C_Class"] == "Diabetes").sum()),
    "FPG_Normal": int((df["FPG_Class"] == "Normal").sum()),
    "FPG_Prediabetes": int((df["FPG_Class"] == "Prediabetes").sum()),
    "FPG_Diabetes": int((df["FPG_Class"] == "Diabetes").sum()),
    "Agreement": agreement,
    "Disagreement": disagreement,
    "FPG_Higher": int((df["Disagreement_Type"] == "FPG_Higher").sum()),
    "A1C_Higher": int((df["Disagreement_Type"] == "A1C_Higher").sum()),
}

for key, expected in historical.items():
    actual = reconstructed[key]
    status = "MATCH" if actual == expected else "DIFFERENCE"

    print(
        f"{key:<22} "
        f"Reconstructed: {actual:>5} | "
        f"Historical: {expected:>5} | {status}"
    )

print("\nAUDIT COMPLETED")
