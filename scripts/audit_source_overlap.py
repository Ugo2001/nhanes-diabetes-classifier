
import os
import pandas as pd
import pyreadstat

base = "data/raw"

datasets = {}

files = [
    "GLU_J.xpt",
    "GHB_J.xpt",
    "DEMO_J.xpt",
    "BMX_J.xpt",
    "FASTQX_J.xpt",
    "DIQ_J.xpt"
]

print("\nNHANES PARTICIPANT OVERLAP AUDIT")
print("=" * 75)

for filename in files:
    df, meta = pyreadstat.read_xport(
        os.path.join(base, filename)
    )

    datasets[filename] = set(df["SEQN"].dropna())

    print(f"{filename}: {len(datasets[filename])} unique participants")

print("\nPAIRWISE PARTICIPANT OVERLAP")
print("=" * 75)

for i, file_a in enumerate(files):
    for file_b in files[i + 1:]:
        overlap = datasets[file_a] & datasets[file_b]

        print(
            f"{file_a} vs {file_b}: "
            f"{len(overlap)} shared participants"
        )

print("\nLABORATORY PARTICIPANT INTERSECTION")
print("=" * 75)

glu = datasets["GLU_J.xpt"]
ghb = datasets["GHB_J.xpt"]

print("GLU participants:", len(glu))
print("GHB participants:", len(ghb))
print("Present in both:", len(glu & ghb))
print("GLU only:", len(glu - ghb))
print("GHB only:", len(ghb - glu))

print("\nOVERLAP WITH OTHER DATASETS")
print("=" * 75)

lab_intersection = glu & ghb

for filename in files[2:]:
    shared = lab_intersection & datasets[filename]

    print(
        f"Both laboratory datasets + {filename}: "
        f"{len(shared)} participants"
    )

print("\nAUDIT COMPLETED")
