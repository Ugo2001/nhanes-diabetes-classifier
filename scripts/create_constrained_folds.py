
from pathlib import Path

import numpy as np
import pandas as pd


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

INPUT_FILE = Path(
    "data/processed/nhanes_modeling_predictor_base_v2.csv"
)

OUTPUT_FILE = Path(
    "data/processed/nhanes_constrained_folds.csv"
)

SEED = 42
N_FOLDS = 5
PSUS_PER_FOLD = 6

N_RESTARTS = 20
ITERATIONS_PER_RESTART = 25000


# ------------------------------------------------------------
# LOAD AND VALIDATE DATA
# ------------------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "SEQN",
    "SDMVSTRA",
    "SDMVPSU",
    "A1C_Class",
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if df[required_columns].isna().any().any():
    raise ValueError(
        "Missing values detected in required columns."
    )

if df["SEQN"].duplicated().any():
    raise ValueError("Duplicate SEQN values detected.")

expected_classes = {
    "Normal",
    "Prediabetes",
    "Diabetes",
}

observed_classes = set(df["A1C_Class"].unique())

if observed_classes != expected_classes:
    raise ValueError(
        "Unexpected A1C_Class categories. "
        f"Observed: {observed_classes}"
    )

df["SDMVSTRA"] = df["SDMVSTRA"].astype(int)
df["SDMVPSU"] = df["SDMVPSU"].astype(int)

df["PSU_Group"] = (
    df["SDMVSTRA"].astype(str)
    + "_"
    + df["SDMVPSU"].astype(str)
)


# ------------------------------------------------------------
# VALIDATE SURVEY STRUCTURE
# ------------------------------------------------------------

psu_stratum_counts = (
    df.groupby("PSU_Group")["SDMVSTRA"].nunique()
)

if not (psu_stratum_counts == 1).all():
    raise ValueError(
        "At least one PSU_Group maps to multiple strata."
    )

psu_table = (
    df.groupby(
        ["SDMVSTRA", "PSU_Group", "SDMVPSU"],
        as_index=False
    )
    .agg(
        N=("SEQN", "size"),
        Normal=("A1C_Class", lambda x: (x == "Normal").sum()),
        Prediabetes=(
            "A1C_Class",
            lambda x: (x == "Prediabetes").sum()
        ),
        Diabetes=(
            "A1C_Class",
            lambda x: (x == "Diabetes").sum()
        ),
    )
)

stratum_psu_counts = (
    psu_table.groupby("SDMVSTRA").size()
)

if len(stratum_psu_counts) != 15:
    raise ValueError(
        f"Expected 15 strata; found {len(stratum_psu_counts)}."
    )

if not (stratum_psu_counts == 2).all():
    raise ValueError(
        "Every stratum must contain exactly two PSUs."
    )

if len(psu_table) != 30:
    raise ValueError(
        f"Expected 30 PSUs; found {len(psu_table)}."
    )


# ------------------------------------------------------------
# PREPARE PSU-LEVEL CLASS COUNTS
# ------------------------------------------------------------

classes = ["Normal", "Prediabetes", "Diabetes"]

strata = sorted(psu_table["SDMVSTRA"].unique())

psus_by_stratum = {}

for stratum in strata:
    subset = psu_table[
        psu_table["SDMVSTRA"] == stratum
    ].sort_values("PSU_Group")

    psus_by_stratum[stratum] = (
        subset.to_dict("records")
    )

total_class_counts = np.array([
    (df["A1C_Class"] == category).sum()
    for category in classes
], dtype=float)

total_n = len(df)

global_class_proportions = (
    total_class_counts / total_n
)

psu_lookup = psu_table.set_index("PSU_Group")

psu_class_counts = {
    row["PSU_Group"]: np.array(
        [row[c] for c in classes],
        dtype=float
    )
    for _, row in psu_table.iterrows()
}

psu_sizes = {
    row["PSU_Group"]: int(row["N"])
    for _, row in psu_table.iterrows()
}


# ------------------------------------------------------------
# GENERATE A VALID INITIAL ALLOCATION
# ------------------------------------------------------------

def generate_valid_allocation(rng):

    fold_slots = np.repeat(
        np.arange(N_FOLDS),
        PSUS_PER_FOLD
    )

    while True:
        rng.shuffle(fold_slots)
        pairs = fold_slots.reshape(15, 2)

        if not np.any(pairs[:, 0] == pairs[:, 1]):
            break

    allocation = {}

    for i, stratum in enumerate(strata):

        first_psu, second_psu = (
            psus_by_stratum[stratum]
        )

        allocation[first_psu["PSU_Group"]] = int(
            pairs[i, 0]
        )

        allocation[second_psu["PSU_Group"]] = int(
            pairs[i, 1]
        )

    return allocation


# ------------------------------------------------------------
# SCORE AN ALLOCATION
# ------------------------------------------------------------

def calculate_score(allocation):

    fold_class_counts = np.zeros(
        (N_FOLDS, len(classes)),
        dtype=float
    )

    fold_sizes = np.zeros(
        N_FOLDS,
        dtype=float
    )

    for psu_group, fold in allocation.items():

        fold_class_counts[fold] += (
            psu_class_counts[psu_group]
        )

        fold_sizes[fold] += psu_sizes[psu_group]

    expected_counts = (
        fold_sizes[:, None]
        * global_class_proportions[None, :]
    )

    class_score = np.sum(
        (
            fold_class_counts - expected_counts
        ) ** 2
        / np.maximum(expected_counts, 1)
    )

    target_fold_size = total_n / N_FOLDS

    size_score = np.sum(
        (fold_sizes - target_fold_size) ** 2
        / target_fold_size
    )

    return float(class_score + 0.25 * size_score)


# ------------------------------------------------------------
# IMPROVE ALLOCATION USING SIMULATED ANNEALING
# ------------------------------------------------------------

def improve_allocation(initial_allocation, rng):

    current = initial_allocation.copy()
    current_score = calculate_score(current)

    best = current.copy()
    best_score = current_score

    psu_groups = list(current.keys())

    start_temperature = 0.08
    end_temperature = 0.0001

    for iteration in range(ITERATIONS_PER_RESTART):

        progress = (
            iteration
            / max(ITERATIONS_PER_RESTART - 1, 1)
        )

        temperature = (
            start_temperature
            * (
                end_temperature
                / start_temperature
            ) ** progress
        )

        first, second = rng.choice(
            psu_groups,
            size=2,
            replace=False
        )

        first_stratum = int(
            psu_lookup.loc[first, "SDMVSTRA"]
        )

        second_stratum = int(
            psu_lookup.loc[second, "SDMVSTRA"]
        )

        if first_stratum == second_stratum:
            continue

        first_fold = current[first]
        second_fold = current[second]

        if first_fold == second_fold:
            continue

        first_partner = next(
            record["PSU_Group"]
            for record in psus_by_stratum[first_stratum]
            if record["PSU_Group"] != first
        )

        second_partner = next(
            record["PSU_Group"]
            for record in psus_by_stratum[second_stratum]
            if record["PSU_Group"] != second
        )

        # Reject swaps that would place paired PSUs
        # from the same stratum in the same fold.
        if current[first_partner] == second_fold:
            continue

        if current[second_partner] == first_fold:
            continue

        # Propose the swap.
        current[first] = second_fold
        current[second] = first_fold

        candidate_score = calculate_score(current)

        score_increase = candidate_score - current_score

        if score_increase <= 0:
            accept = True

        else:
            acceptance_probability = np.exp(
                -score_increase / temperature
            )

            accept = (
                rng.random() < acceptance_probability
            )

        if accept:

            current_score = candidate_score

            if current_score < best_score:
                best = current.copy()
                best_score = current_score

        else:

            # Revert rejected swap.
            current[first] = first_fold
            current[second] = second_fold

    return best, best_score


# ------------------------------------------------------------
# RUN REPRODUCIBLE SEARCH
# ------------------------------------------------------------

rng = np.random.default_rng(SEED)

overall_best = None
overall_best_score = np.inf

for restart in range(N_RESTARTS):

    initial = generate_valid_allocation(rng)

    candidate, candidate_score = improve_allocation(
        initial,
        rng
    )

    if candidate_score < overall_best_score:
        overall_best = candidate.copy()
        overall_best_score = candidate_score

    print(
        f"Restart {restart + 1:02d}/{N_RESTARTS}: "
        f"score={candidate_score:.6f}; "
        f"best={overall_best_score:.6f}"
    )


# ------------------------------------------------------------
# BUILD PARTICIPANT-LEVEL FOLD ASSIGNMENTS
# ------------------------------------------------------------

fold_mapping = pd.DataFrame(
    [
        {
            "PSU_Group": psu_group,
            "Fold": fold + 1,
        }
        for psu_group, fold in overall_best.items()
    ]
)

output = df[
    [
        "SEQN",
        "SDMVSTRA",
        "SDMVPSU",
        "PSU_Group",
        "A1C_Class",
    ]
].merge(
    fold_mapping,
    on="PSU_Group",
    how="left",
    validate="many_to_one"
)


# ------------------------------------------------------------
# FINAL VALIDATION
# ------------------------------------------------------------

if output["Fold"].isna().any():
    raise RuntimeError(
        "Some participants were not assigned a fold."
    )

if output["PSU_Group"].nunique() != 30:
    raise RuntimeError(
        "Unexpected number of PSU groups in output."
    )

psu_fold_counts = (
    output.groupby("PSU_Group")["Fold"].nunique()
)

if not (psu_fold_counts == 1).all():
    raise RuntimeError(
        "A PSU appears in more than one fold."
    )

psu_counts_by_fold = (
    output.groupby("Fold")["PSU_Group"].nunique()
    .sort_index()
)

if not (psu_counts_by_fold == PSUS_PER_FOLD).all():
    raise RuntimeError(
        "Fold PSU counts are not exactly six."
    )

stratum_fold_counts = (
    output.groupby("SDMVSTRA")["Fold"].nunique()
)

if not (stratum_fold_counts == 2).all():
    raise RuntimeError(
        "At least one stratum has both PSUs in the same fold."
    )

class_counts_by_fold = pd.crosstab(
    output["Fold"],
    output["A1C_Class"]
).reindex(
    index=range(1, N_FOLDS + 1),
    columns=classes,
    fill_value=0
)

if (class_counts_by_fold == 0).any().any():
    raise RuntimeError(
        "At least one fold is missing an outcome class."
    )

if len(output) != len(df):
    raise RuntimeError(
        "Output participant count differs from input."
    )

if output["SEQN"].nunique() != df["SEQN"].nunique():
    raise RuntimeError(
        "Participant identifiers do not match input."
    )


# ------------------------------------------------------------
# SAVE OUTPUT
# ------------------------------------------------------------

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

output = output.sort_values("SEQN")

output.to_csv(
    OUTPUT_FILE,
    index=False
)


# ------------------------------------------------------------
# REPORT
# ------------------------------------------------------------

print("\nCONSTRAINED FOLD ALLOCATION")
print("----------------------------------------")

print(f"Participants: {len(output)}")
print(f"PSUs: {output['PSU_Group'].nunique()}")
print(f"Strata: {output['SDMVSTRA'].nunique()}")
print(f"Folds: {N_FOLDS}")
print(f"Best objective score: {overall_best_score:.6f}")

print("\nPSUs per fold:")
print(psu_counts_by_fold.to_string())

print("\nParticipants per fold:")
print(
    output.groupby("Fold").size().to_string()
)

print("\nA1C class counts by fold:")
print(class_counts_by_fold.to_string())

print("\nA1C class proportions by fold:")
print(
    output.groupby("Fold")["A1C_Class"]
    .value_counts(normalize=True)
    .unstack(fill_value=0)
    .reindex(columns=classes)
    .round(4)
    .to_string()
)

print("\nStratum separation:")
print(
    stratum_fold_counts.value_counts()
    .sort_index()
    .to_string()
)

print("\nVALIDATION PASSED")
print(f"Saved: {OUTPUT_FILE}")
