
library(survey)

options(survey.lonely.psu = "adjust")

data <- read.csv(
  "data/processed/nhanes_reconstructed_adult_complete_lab.csv"
)

# Reconstruct BMI categories
data$BMI_Category <- cut(
  data$BMXBMI,
  breaks = c(-Inf, 18.5, 25, 30, Inf),
  right = FALSE,
  labels = c(
    "Underweight",
    "Normal weight",
    "Overweight",
    "Obesity"
  )
)

data$BMI_Category <- factor(
  data$BMI_Category,
  levels = c(
    "Underweight",
    "Normal weight",
    "Overweight",
    "Obesity"
  )
)

cat("\nBMI CATEGORY COUNTS BEFORE MISSING-VALUE EXCLUSION\n")
print(table(data$BMI_Category, useNA = "ifany"))

# Exclude missing BMI categories, as in the original subgroup analysis
bmi_data <- subset(
  data,
  !is.na(BMI_Category)
)

cat("\nBMI ANALYSIS SAMPLE\n")
cat("===================\n")
cat("Complete BMI participants:", nrow(bmi_data), "\n")
cat("Excluded for missing BMI:", sum(is.na(data$BMI_Category)), "\n")

cat("\nBMI CATEGORY COUNTS IN ANALYSIS SAMPLE\n")
print(table(bmi_data$BMI_Category))

# Construct complex survey design
design <- svydesign(
  id = ~SDMVPSU,
  strata = ~SDMVSTRA,
  weights = ~WTSAF2YR,
  nest = TRUE,
  data = bmi_data
)

cat("\nSurvey degrees of freedom:", degf(design), "\n")

outcomes <- c(
  "Disagreement",
  "FPG_Higher",
  "A1C_Higher"
)

# Weighted outcome proportions and confidence intervals
estimate_results <- data.frame()

for (bmi_category in levels(bmi_data$BMI_Category)) {

  subgroup_design <- subset(
    design,
    BMI_Category == bmi_category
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
        BMI_Category = bmi_category,
        Outcome = outcome,
        Unweighted_N = sum(
          bmi_data$BMI_Category == bmi_category
        ),
        Weighted_Proportion = as.numeric(coef(estimate)),
        Standard_Error = as.numeric(SE(estimate)),
        CI_Lower = confidence_interval[1, 1],
        CI_Upper = confidence_interval[1, 2]
      )
    )
  }
}

cat("\nWEIGHTED OUTCOME PROPORTIONS BY BMI CATEGORY\n")
cat("============================================\n")
print(estimate_results, row.names = FALSE)

# Rao-Scott second-order correction F-tests
significance_results <- data.frame()

for (outcome in outcomes) {

  formula <- as.formula(
    paste("~", outcome, "+ BMI_Category")
  )

  test <- svychisq(
    formula,
    design,
    statistic = "F"
  )

  significance_results <- rbind(
    significance_results,
    data.frame(
      Subgroup = "BMI_Category",
      Outcome = outcome,
      F_statistic = as.numeric(test$statistic),
      Numerator_df = as.numeric(test$parameter[1]),
      Denominator_df = as.numeric(test$parameter[2]),
      P_value = as.numeric(test$p.value)
    )
  )
}

cat("\nSURVEY-ADJUSTED BMI SIGNIFICANCE TESTS\n")
cat("======================================\n")
print(significance_results, row.names = FALSE)

# Save results
write.csv(
  estimate_results,
  "results/reconstructed_bmi_weighted_estimates.csv",
  row.names = FALSE
)

write.csv(
  significance_results,
  "results/reconstructed_bmi_significance_tests.csv",
  row.names = FALSE
)

cat("\nFiles saved:\n")
cat("results/reconstructed_bmi_weighted_estimates.csv\n")
cat("results/reconstructed_bmi_significance_tests.csv\n")

cat("\nBMI SUBGROUP ANALYSIS COMPLETED\n")
