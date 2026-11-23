import os
import pyreadstat
import pandas as pd

raw_dir = "data/raw"

files = [
    "BMX_J.xpt",
    "DEMO_J.xpt",
    "DIQ_J.xpt",
    "FASTQX_J.xpt",
    "GHB_J.xpt",
    "GLU_J.xpt"
]

results = []

for filename in files:
    path = os.path.join(raw_dir, filename)

    df, meta = pyreadstat.read_xport(path)

    missing = int(df["SEQN"].isna().sum())
    duplicates = int(df["SEQN"].duplicated().sum())
    unique = int(df["SEQN"].nunique())

    results.append({
        "Dataset": filename,
        "Total_Rows": len(df),
        "Missing_SEQN": missing,
        "Duplicate_SEQN": duplicates,
        "Unique_SEQN": unique,
        "Integrity_Status": (
            "PASS" if missing == 0 and duplicates == 0
            else "REVIEW"
        )
    })

audit = pd.DataFrame(results)

print("\nSEQN JOIN-INTEGRITY AUDIT")
print("=" * 75)
print(audit.to_string(index=False))

print("\nOVERALL RESULT")
print("=" * 75)

if (audit["Integrity_Status"] == "PASS").all():
    print("PASS: All six datasets have unique, non-missing SEQN values.")
else:
    print("REVIEW REQUIRED: One or more datasets contain SEQN issues.")

audit.to_csv("seqn_integrity_audit.csv", index=False)

print("\nSaved: seqn_integrity_audit.csv")