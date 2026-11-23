
library(survey)

options(survey.lonely.psu = "adjust")

data <- read.csv(
  "data/processed/nhanes_reconstructed_adult_complete_lab.csv"
)

# Reconstruct the original age groups
data$Age_Group <- cut(
  data$RIDAGEYR,
  breaks = c(20, 40, 60, Inf),
  right = FALSE,
  labels = c("20-39", "40-59", "60+")
)

data$Age_Group <- factor(
  data$Age_Group,
  levels = c("20-39", "40-59", "60+")
)

# Confirm age-group classification
cat("\nAGE GROUP COUNTS\n")
print(table(data$Age_Group, useNA = "ifany"))

# Construct NHANES complex survey design
design <- svydesign(
  id = ~SDMVPSU,
  strata = ~SDMVSTRA,
  weights = ~WTSAF2YR,
  nest = TRUE,
  data = data
)

cat("\nAGE SUBGROUP ANALYSIS\n")
cat("=====================\n")
cat("Total participants:", nrow(data), "\n")
cat("Survey degrees of freedom:", degf(design), "\n")

outcomes <- c(
  "Disagreement",
  "FPG_Higher",
  "A1C_Higher"
)

# Weighted outcome proportions and confidence intervals
estimate_results <- data.frame()

for (age_group in levels(data$Age_Group)) {

  subgroup_design <- subset(
    design,
    Age_Group == age_group
  )

  for (outcome in outcomes) {

    formula <- as.formula(paste("~", outcome))

    estimate <- svymean(
      formula,
      subgroup_design,
      na.rm = TRUE
    )

    confidence_interval <- confint(estimate)

    estimate_results <- rbind(
      estimate_results,
      data.frame(
        Age_Group = age_group,
        Outcome = outcome,
        Unweighted_N = sum(data$Age_Group == age_group),
        Weighted_Proportion = as.numeric(coef(estimate)),
        Standard_Error = as.numeric(SE(estimate)),
        CI_Lower = confidence_interval[1, 1],
        CI_Upper = confidence_interval[1, 2]
      )
    )
  }
}

cat("\nWEIGHTED OUTCOME PROPORTIONS BY AGE GROUP\n")
cat("=========================================\n")
print(estimate_results, row.names = FALSE)

# Rao-Scott second-order correction F-tests
significance_results <- data.frame()

for (outcome in outcomes) {

  formula <- as.formula(
    paste("~", outcome, "+ Age_Group")
  )

  test <- svychisq(
    formula,
    design,
    statistic = "F"
  )

  significance_results <- rbind(
    significance_results,
    data.frame(
      Subgroup = "Age_Group",
      Outcome = outcome,
      F_statistic = as.numeric(test$statistic),
      Numerator_df = as.numeric(test$parameter[1]),
      Denominator_df = as.numeric(test$parameter[2]),
      P_value = as.numeric(test$p.value)
    )
  )
}

cat("\nSURVEY-ADJUSTED AGE SIGNIFICANCE TESTS\n")
cat("======================================\n")
print(significance_results, row.names = FALSE)

# Save results
write.csv(
  estimate_results,
  "results/reconstructed_age_weighted_estimates.csv",
  row.names = FALSE
)

write.csv(
  significance_results,
  "results/reconstructed_age_significance_tests.csv",
  row.names = FALSE
)

cat("\nFiles saved:\n")
cat("results/reconstructed_age_weighted_estimates.csv\n")
cat("results/reconstructed_age_significance_tests.csv\n")

cat("\nAGE SUBGROUP ANALYSIS COMPLETED\n")
