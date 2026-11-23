
library(survey)

options(survey.lonely.psu = "adjust")

data_file <- "data/processed/nhanes_reconstructed_adult_complete_lab.csv"
df <- read.csv(data_file)

# Recreate historical sex coding
df$Sex <- factor(
  df$RIAGENDR,
  levels = c(1, 2),
  labels = c("Male", "Female")
)

outcomes <- c(
  "Disagreement",
  "FPG_Higher",
  "A1C_Higher"
)

# Construct the complex survey design
design <- svydesign(
  id = ~SDMVPSU,
  strata = ~SDMVSTRA,
  weights = ~WTSAF2YR,
  nest = TRUE,
  data = df
)

cat("SEX SUBGROUP ANALYSIS\n")
cat("=====================\n\n")

cat("Total participants:", nrow(df), "\n")
cat("Female participants:", sum(df$Sex == "Female"), "\n")
cat("Male participants:", sum(df$Sex == "Male"), "\n")
cat("Survey degrees of freedom:", degf(design), "\n")

# Calculate weighted proportions by sex
estimate_rows <- list()

for (sex_group in c("Female", "Male")) {

  subgroup_design <- subset(design, Sex == sex_group)

  for (outcome in outcomes) {

    formula <- as.formula(paste0("~", outcome))

    estimate <- svymean(
      formula,
      subgroup_design,
      na.rm = TRUE
    )

    ci <- confint(estimate)

    estimate_rows[[length(estimate_rows) + 1]] <- data.frame(
      Sex = sex_group,
      Outcome = outcome,
      Unweighted_N = sum(df$Sex == sex_group),
      Weighted_Proportion = as.numeric(coef(estimate)),
      Standard_Error = as.numeric(SE(estimate)),
      CI_Lower = ci[1, 1],
      CI_Upper = ci[1, 2]
    )
  }
}

estimates <- do.call(rbind, estimate_rows)

cat("\nWEIGHTED OUTCOME PROPORTIONS BY SEX\n")
cat("==================================\n\n")

print(
  transform(
    estimates,
    Weighted_Proportion = round(Weighted_Proportion, 8),
    Standard_Error = round(Standard_Error, 8),
    CI_Lower = round(CI_Lower, 8),
    CI_Upper = round(CI_Upper, 8)
  ),
  row.names = FALSE
)

# Historical second-order Rao-Scott F-tests
test_rows <- list()

for (outcome in outcomes) {

  formula <- as.formula(paste0("~", outcome, " + Sex"))

  test <- svychisq(
    formula,
    design,
    statistic = "F"
  )

  test_rows[[length(test_rows) + 1]] <- data.frame(
    Subgroup = "Sex",
    Outcome = outcome,
    F_statistic = as.numeric(test$statistic),
    Numerator_df = as.numeric(test$parameter[1]),
    Denominator_df = as.numeric(test$parameter[2]),
    P_value = as.numeric(test$p.value)
  )
}

tests <- do.call(rbind, test_rows)

cat("\nSURVEY-ADJUSTED SEX SIGNIFICANCE TESTS\n")
cat("======================================\n\n")

print(
  transform(
    tests,
    F_statistic = round(F_statistic, 8),
    Numerator_df = round(Numerator_df, 4),
    Denominator_df = round(Denominator_df, 4),
    P_value = signif(P_value, 8)
  ),
  row.names = FALSE
)

# Save results
dir.create("results", showWarnings = FALSE)

write.csv(
  estimates,
  "results/reconstructed_sex_weighted_estimates.csv",
  row.names = FALSE
)

write.csv(
  tests,
  "results/reconstructed_sex_significance_tests.csv",
  row.names = FALSE
)

cat("\nFiles saved:\n")
cat("results/reconstructed_sex_weighted_estimates.csv\n")
cat("results/reconstructed_sex_significance_tests.csv\n")

cat("\nSEX SUBGROUP ANALYSIS COMPLETED\n")
