
library(survey)

options(survey.lonely.psu = "adjust")

data_file <- "data/processed/nhanes_reconstructed_adult_complete_lab.csv"

df <- read.csv(data_file)

# Reconstruct the NHANES complex survey design
design <- svydesign(
  id = ~SDMVPSU,
  strata = ~SDMVSTRA,
  weights = ~WTSAF2YR,
  nest = TRUE,
  data = df
)

# Estimate weighted proportions and standard errors
estimates <- svymean(
  ~Agreement + FPG_Higher + A1C_Higher,
  design = design,
  na.rm = TRUE
)

# Calculate 95% confidence intervals
confidence_intervals <- confint(estimates)

# Assemble results
results <- data.frame(
  Outcome = names(coef(estimates)),
  Weighted_Proportion = as.numeric(coef(estimates)),
  Standard_Error = as.numeric(SE(estimates)),
  CI_Lower = confidence_intervals[, 1],
  CI_Upper = confidence_intervals[, 2]
)

cat("NHANES SURVEY-ADJUSTED CLASSIFICATION AGREEMENT\n")
cat("================================================\n\n")

cat("Participants:", nrow(df), "\n")
cat("Survey degrees of freedom:", degf(design), "\n\n")

print(
  transform(
    results,
    Weighted_Proportion = round(Weighted_Proportion, 8),
    Standard_Error = round(Standard_Error, 8),
    CI_Lower = round(CI_Lower, 8),
    CI_Upper = round(CI_Upper, 8)
  ),
  row.names = FALSE
)

# Compare against historical benchmarks
historical <- data.frame(
  Outcome = c("Agreement", "FPG_Higher", "A1C_Higher"),
  Historical_Estimate = c(0.58330594, 0.35343849, 0.06325557),
  Historical_SE = c(0.0194, 0.019092, 0.008470)
)

comparison <- merge(results, historical, by = "Outcome")

comparison$Estimate_Difference <-
  comparison$Weighted_Proportion - comparison$Historical_Estimate

comparison$SE_Difference <-
  comparison$Standard_Error - comparison$Historical_SE

cat("\nHISTORICAL BENCHMARK COMPARISON\n")
cat("================================\n\n")

print(
  transform(
    comparison,
    Weighted_Proportion = round(Weighted_Proportion, 8),
    Historical_Estimate = round(Historical_Estimate, 8),
    Estimate_Difference = round(Estimate_Difference, 8),
    Standard_Error = round(Standard_Error, 8),
    Historical_SE = round(Historical_SE, 8),
    SE_Difference = round(SE_Difference, 8)
  ),
  row.names = FALSE
)

# Save the reconstructed results
output_dir <- "results"
dir.create(output_dir, showWarnings = FALSE)

write.csv(
  results,
  file.path(output_dir, "reconstructed_survey_agreement.csv"),
  row.names = FALSE
)

cat("\nResults saved to:")
cat("\nresults/reconstructed_survey_agreement.csv\n")
cat("\nANALYSIS COMPLETED\n")
