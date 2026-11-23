
# Load the three completed subgroup significance files
sex <- read.csv(
  "results/reconstructed_sex_significance_tests.csv"
)

age <- read.csv(
  "results/reconstructed_age_significance_tests.csv"
)

bmi <- read.csv(
  "results/reconstructed_bmi_significance_tests.csv"
)

# Combine all nine tests
all_tests <- rbind(sex, age, bmi)

# Apply Holm correction across all nine p-values
all_tests$Adjusted_P_value <- p.adjust(
  all_tests$P_value,
  method = "holm"
)

# Determine significance before and after correction
all_tests$Raw_Significant <- all_tests$P_value < 0.05

all_tests$Holm_Significant <-
  all_tests$Adjusted_P_value < 0.05

# Display results
cat("\nCOMBINED SUBGROUP SIGNIFICANCE ANALYSIS\n")
cat("=======================================\n")

cat("Total tests:", nrow(all_tests), "\n")
cat("Correction method: Holm\n")
cat("Family-wise significance level: 0.05\n\n")

print(
  all_tests[
    ,
    c(
      "Subgroup",
      "Outcome",
      "F_statistic",
      "Numerator_df",
      "Denominator_df",
      "P_value",
      "Adjusted_P_value",
      "Raw_Significant",
      "Holm_Significant"
    )
  ],
  row.names = FALSE
)

# Save combined results
write.csv(
  all_tests,
  "results/reconstructed_all_subgroup_tests_holm.csv",
  row.names = FALSE
)

cat("\nSUMMARY\n")
cat("=======\n")

cat(
  "Raw significant tests:",
  sum(all_tests$Raw_Significant),
  "\n"
)

cat(
  "Holm-adjusted significant tests:",
  sum(all_tests$Holm_Significant),
  "\n"
)

cat("\nSaved:\n")
cat("results/reconstructed_all_subgroup_tests_holm.csv\n")

cat("\nHOLM CORRECTION COMPLETED\n")
