
import os
import pyreadstat

files = [
    "BMX_J.xpt",
    "DEMO_J.xpt",
    "DIQ_J.xpt",
    "FASTQX_J.xpt",
    "GHB_J.xpt",
    "GLU_J.xpt"
]

base = "data/raw"

print("\nNHANES RAW DATA INVENTORY")
print("=" * 90)

for filename in files:
    path = os.path.join(base, filename)

    df, meta = pyreadstat.read_xport(path)

    print(f"\nDATASET: {filename}")
    print(f"ROWS: {len(df)}")
    print(f"COLUMNS: {len(df.columns)}")
    print("VARIABLES:")
    print(", ".join(df.columns))

print("\nINVENTORY COMPLETED")
