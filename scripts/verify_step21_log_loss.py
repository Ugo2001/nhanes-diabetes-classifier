from pathlib import Path
import pandas as pd
from sklearn.metrics import log_loss

directory = Path("data/model_outputs/step21_oof_diagnostic_audit")

predictions = pd.read_csv(
    directory / "step21_normalised_oof_predictions.csv"
)
corrected = pd.read_csv(
    directory / "step21_overall_metrics_corrected.csv"
)

labels = ["Diabetes", "Normal", "Prediabetes"]
probability_columns = [f"Probability_{label}" for label in labels]

maximum_difference = 0.0

for _, row in corrected.iterrows():
    subset = predictions.loc[
        (predictions["Model"] == row["Model"])
        & (predictions["Training_Type"] == row["Training_Type"])
    ]

    actual = subset["Actual"].to_numpy()
    probabilities = subset[probability_columns].to_numpy(dtype=float)
    weights = subset["Survey_Weight"].to_numpy(dtype=float)

    unweighted = log_loss(actual, probabilities, labels=labels)
    weighted = log_loss(
        actual,
        probabilities,
        labels=labels,
        sample_weight=weights,
    )

    difference = max(
        abs(unweighted - row["Unweighted_Log_Loss"]),
        abs(weighted - row["Survey_Weighted_Log_Loss"]),
    )
    maximum_difference = max(maximum_difference, difference)

    print(
        f"{row['Model']} | {row['Training_Type']} | "
        f"N={len(subset)} | "
        f"Unweighted: {unweighted:.10f} "
        f"(saved {row['Unweighted_Log_Loss']:.10f}) | "
        f"Weighted: {weighted:.10f} "
        f"(saved {row['Survey_Weighted_Log_Loss']:.10f})"
    )

print(f"\nMaximum absolute difference: {maximum_difference:.12g}")