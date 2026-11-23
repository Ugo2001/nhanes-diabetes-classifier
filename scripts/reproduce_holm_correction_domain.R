
# ============================================================
# DOMAIN-BASED HOLM CORRECTION AND COMPARISON
# ============================================================

# Project root
project_dir <- getwd()

# Input files
sex_file <- file.path(
  project_dir,
  "results",
  "reconstructed_sex_significance_tests_domain.csv"
)

age_file <- file.path(
  project_dir,
  "results",
  "reconstructed_age_significance_tests_domain.csv"
)

bmi_file <- file.path(
  project_dir,
  "results",
  "reconstructed_bmi_significance_tests_domain.csv"
)

original_file <- file.path(
  project_dir,
  "results",
  "reconstructed_all_subgroup_tests_holm.csv"
)

# Output files
domain_output_file <- file.path(
  project_dir,
  "results",
  "reconstructed_all_subgroup_tests_holm_domain.csv"
)

comparison_output_file <- file.path(
  project_dir,
  "results",
  "holm_domain_vs_original_comparison.csv"
)

# ------------------------------------------------------------
# 1. Check input files
# ------------------------------------------------------------

input_files <- c(
  sex_file,
  age_file,
  bmi_file,
  original_file
)

missing_files <- input_files[!file.exists(input_files)]

if (length(missing_files) > 0) {
  stop(
    "Missing required input file(s):\n",
    paste(missing_files, collapse = "\n")
  )
}

# ------------------------------------------------------------
# 2. Read domain-based significance results
# ------------------------------------------------------------

sex_results <- read.csv(sex_file, stringsAsFactors = FALSE)
age_results <- read.csv(age_file, stringsAsFactors = FALSE)
bmi_results <- read.csv(bmi_file, stringsAsFactors = FALSE)

required_columns <- c(
  "Subgroup",
  "Outcome",
  "F_statistic",
  "Numerator_df",
  "Denominator_df",
  "P_value"
)

check_columns <- function(data, label) {
  missing_columns <- setdiff(required_columns, names(data))

  if (length(missing_columns) > 0) {
    stop(
      label,
      " is missing required columns: ",
      paste(missing_columns, collapse = ", ")
    )
  }
}

check_columns(sex_results, "Sex results")
check_columns(age_results, "Age results")
check_columns(bmi_results, "BMI results")

# ------------------------------------------------------------
# 3. Combine all nine tests
# ------------------------------------------------------------

domain_results <- rbind(
  sex_results[, required_columns],
  age_results[, required_columns],
  bmi_results[, required_columns]
)

if (nrow(domain_results) != 9) {
  stop(
    "Expected exactly 9 subgroup tests, but found ",
    nrow(domain_results)
  )
}

if (anyDuplicated(
  paste(domain_results$Subgroup, domain_results$Outcome)
) > 0) {
  stop("Duplicate subgroup/outcome combinations detected.")
}

if (anyNA(domain_results$P_value)) {
  stop("Missing p-values detected.")
}

if (any(
  domain_results$P_value < 0 |
  domain_results$P_value > 1
)) {
  stop("P-values must be between 0 and 1.")
}

# ------------------------------------------------------------
# 4. Apply Holm correction across all nine tests
# ------------------------------------------------------------

domain_results$Adjusted_P_value <- p.adjust(
  domain_results$P_value,
  method = "holm"
)

domain_results$Raw_Significant <- (
  domain_results$P_value < 0.05
)

domain_results$Holm_Significant <- (
  domain_results$Adjusted_P_value < 0.05
)

# Preserve the original column order
domain_results <- domain_results[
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
]

# ------------------------------------------------------------
# 5. Read original Holm results
# ------------------------------------------------------------

original_results <- read.csv(
  original_file,
  stringsAsFactors = FALSE
)

original_required <- c(
  "Subgroup",
  "Outcome",
  "P_value",
  "Adjusted_P_value",
  "Holm_Significant"
)

missing_original_columns <- setdiff(
  original_required,
  names(original_results)
)

if (length(missing_original_columns) > 0) {
  stop(
    "Original Holm file is missing columns: ",
    paste(missing_original_columns, collapse = ", ")
  )
}

# ------------------------------------------------------------
# 6. Match domain results to original results
# ------------------------------------------------------------

comparison <- merge(
  domain_results,
  original_results[
    ,
    c(
      "Subgroup",
      "Outcome",
      "P_value",
      "Adjusted_P_value",
      "Holm_Significant"
    )
  ],
  by = c("Subgroup", "Outcome"),
  suffixes = c("_Domain", "_Original"),
  all = TRUE,
  sort = FALSE
)

if (nrow(comparison) != 9) {
  stop(
    "Comparison did not produce exactly 9 matched test rows."
  )
}

if (anyNA(comparison$P_value_Domain) ||
    anyNA(comparison$P_value_Original)) {
  stop("Some domain tests could not be matched to original tests.")
}

# ------------------------------------------------------------
# 7. Compare p-values and Holm-adjusted results
# ------------------------------------------------------------

tolerance <- 1e-10

comparison$Raw_P_value_Match <- (
  abs(
    comparison$P_value_Domain -
    comparison$P_value_Original
  ) <= tolerance
)

comparison$Adjusted_P_value_Match <- (
  abs(
    comparison$Adjusted_P_value_Domain -
    comparison$Adjusted_P_value_Original
  ) <= tolerance
)

comparison$Holm_Significance_Match <- (
  comparison$Holm_Significant_Domain ==
  comparison$Holm_Significant_Original
)

comparison$All_Results_Match <- (
  comparison$Raw_P_value_Match &
  comparison$Adjusted_P_value_Match &
  comparison$Holm_Significance_Match
)

# ------------------------------------------------------------
# 8. Save outputs
# ------------------------------------------------------------

write.csv(
  domain_results,
  domain_output_file,
  row.names = FALSE
)

write.csv(
  comparison,
  comparison_output_file,
  row.names = FALSE
)

# ------------------------------------------------------------
# 9. Print audit summary
# ------------------------------------------------------------

cat("\n============================================\n")
cat("DOMAIN-BASED HOLM CORRECTION AUDIT\n")
cat("============================================\n")

cat("\nNumber of tests:", nrow(domain_results), "\n")

cat(
  "Raw significant tests:",
  sum(domain_results$Raw_Significant),
  "\n"
)

cat(
  "Holm significant tests:",
  sum(domain_results$Holm_Significant),
  "\n"
)

cat("\nDOMAIN-BASED HOLM RESULTS\n")
print(domain_results, row.names = FALSE)

cat("\nCOMPARISON WITH ORIGINAL RESULTS\n")

print(
  comparison[
    ,
    c(
      "Subgroup",
      "Outcome",
      "P_value_Domain",
      "Adjusted_P_value_Domain",
      "Adjusted_P_value_Original",
      "Holm_Significant_Domain",
      "Holm_Significant_Original",
      "All_Results_Match"
    )
  ],
  row.names = FALSE
)

cat("\nMATCH SUMMARY\n")

cat(
  "Raw p-values matching:",
  sum(comparison$Raw_P_value_Match),
  "/ 9\n"
)

cat(
  "Adjusted p-values matching:",
  sum(comparison$Adjusted_P_value_Match),
  "/ 9\n"
)

cat(
  "Holm significance decisions matching:",
  sum(comparison$Holm_Significance_Match),
  "/ 9\n"
)

cat(
  "All results matching:",
  sum(comparison$All_Results_Match),
  "/ 9\n"
)

if (all(comparison$All_Results_Match)) {
  cat("\nAUDIT STATUS: PASS\n")
  cat(
    "Domain-based Holm results reproduce the original ",
    "results within the specified tolerance.\n"
  )
} else {
  cat("\nAUDIT STATUS: REVIEW REQUIRED\n")
  cat(
    "At least one result differs from the original results.\n"
  )
}

cat("\nOUTPUT FILES\n")
cat(domain_output_file, "\n")
cat(comparison_output_file, "\n")

cat("\n============================================\n")
