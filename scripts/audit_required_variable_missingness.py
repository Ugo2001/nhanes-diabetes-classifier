from pathlib import Path
import pyreadstat
import pandas as pd

RAW_DIR = Path("data") / "raw"

# Required variables grouped by their source datasets
DATASETS = {
    "GLU_J.xpt": [
        "SEQN",
        "WTSAF2YR",
        "LBXGLU",
    ],
    "GHB_J.xpt": [
        "SEQN",
        "LBXGH",
    ],
    "DEMO_J.xpt": [
        "SEQN",
        "RIDAGEYR",
        "RIAGENDR",
        "SDMVSTRA",
        "SDMVPSU",
    ],
    "BMX_J.xpt": [
        "SEQN",
        "BMXBMI",
    ],
    "FASTQX_J.xpt": [
        "SEQN",
        "PHAFSTHR",
        "PHAFSTMN",
    ],
    "DIQ_J.xpt": [
        "SEQN",
        "DIQ010",
    ],
}

print("=" * 85)
print("NHANES REQUIRED-VARIABLE MISSINGNESS AUDIT")
print("=" * 85)

for filename, required_columns in DATASETS.items():
    filepath = RAW_DIR / filename

    if not filepath.exists():
        print(f"\nERROR: File not found: {filepath}")
        continue

    df, metadata = pyreadstat.read_xport(filepath)

    print(f"\nDATASET: {filename}")
    print("-" * 85)
    print(f"Total records: {len(df)}")

    for column in required_columns:
        if column not in df.columns:
            print(f"{column}: COLUMN NOT FOUND")
            continue

        missing = int(df[column].isna().sum())
        valid = len(df) - missing
        percentage = (missing / len(df) * 100) if len(df) else 0

        print(
            f"{column:<12} "
            f"Valid: {valid:>6} | "
            f"Missing: {missing:>6} | "
            f"Missing %: {percentage:>7.2f}%"
        )

print("\n" + "=" * 85)
print("MISSINGNESS AUDIT COMPLETED")
print("=" * 85)