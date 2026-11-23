
library(survey)

options(survey.lonely.psu = "adjust")

# ------------------------------------------------------------
# FILE PATHS
# ------------------------------------------------------------

data_file <- "data/processed/nhanes_reconstructed_fasting_design_base.csv"

weighted_output <- "results/reconstructed_age_weighted_estimates_domain.csv"
test_output <- "results/reconstructed_age_significance_tests_domain.csv"

original_weighted <- "results/reconstructed_age_weighted_estimates.csv"
original_tests <- "results/reconstructed_age_significance_tests.csv"


# ------------------------------------------------------------
# LOAD AND VALIDATE DATA
# ------------------------------------------------------------

df <- read.csv(data_file)

stopifnot(nrow(df) == 2711)
stopifnot(length(unique(df$SEQN)) == 2711)
stopifnot(sum(df$Analytical_Domain == 1) == 2292)
stopifnot(all(df$WTSAF2YR > 0))
stopifnot(!anyNA(df$SDMVSTRA))
stopifnot(!anyNA(df$SDMVPSU))
stopifnot(!anyNA(df$RIDAGEYR))

# Age groups
df$Age_Group <- cut(
  df$RIDAGEYR,
  breaks = c(20, 40, 60, Inf),
  right = FALSE,
  labels = c("20-39", "40-59", "60+")
)

# The analytical domain contains adults aged 20 or older.
stopifnot(
  all(!is.na(df$Age_Group[df$Analytical_Domain == 1]))
)


# ------------------------------------------------------------
# CONSTRUCT FULL SURVEY DESIGN
# ------------------------------------------------------------

full_design <- svydesign(
  id = ~SDMVPSU,
  strata = ~SDMVSTRA,
  weights = ~WTSAF2YR,
  nest = TRUE,
  data = df
)


# ------------------------------------------------------------
# APPLY ANALYTICAL DOMAIN
# ------------------------------------------------------------

domain_design <- subset(
  full_design,
  Analytical_Domain == 1
)

cat("DOMAIN-BASED AGE SUBGROUP ANALYSIS\n")
cat("=================================\n\n")

cat("Full design-base participants:", nrow(df), "\n")
cat("Analytical-domain participants:",
    nrow(domain_design$variables), "\n")
cat("Survey degrees of freedom:", degf(domain_design), "\n\n")

cat("AGE GROUP COUNTS\n")
cat("----------------\n")

print(table(domain_design$variables$Age_Group))


# ------------------------------------------------------------
# AGE-SPECIFIC WEIGHTED ESTIMATES
# ------------------------------------------------------------

outcomes <- c(
  "Disagreement",
  "FPG_Higher",
  "A1C_Higher"
)

age_groups <- c("20-39", "40-59", "60+")

estimate_list <- list()

for (age_group in age_groups) {

  age_design <- subset(
    domain_design,
    Age_Group == age_group
  )

  for (outcome in outcomes) {

    estimate <- svymean(
      as.formula(paste0("~", outcome)),
      design = age_design,
      na.rm = TRUE
    )

    ci <- confint(estimate)

    estimate_list[[paste(age_group, outcome, sep = "_")]] <-
      data.frame(
        Age_Group = age_group,
        Outcome = outcome,
        Weighted_Proportion = as.numeric(coef(estimate)[1]),
        Standard_Error = as.numeric(SE(estimate)[1]),
        CI_Lower = as.numeric(ci[1, 1]),
        CI_Upper = as.numeric(ci[1, 2])
      )
  }
}

weighted_results <- do.call(
  rbind,
  estimate_list
)

rownames(weighted_results) <- NULL


# ------------------------------------------------------------
# RAO-SCOTT SECOND-ORDER F TESTS
# ------------------------------------------------------------

test_results <- data.frame(
  Subgroup = character(),
  Outcome = character(),
  F_statistic = numeric(),
  Numerator_df = numeric(),
  Denominator_df = numeric(),
  P_value = numeric(),
  stringsAsFactors = FALSE
)

for (outcome in outcomes) {

  test <- svychisq(
    as.formula(paste0("~Age_Group+", outcome)),
    design = domain_design,
    statistic = "F"
  )

  test_results <- rbind(
    test_results,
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


# ------------------------------------------------------------
# DISPLAY WEIGHTED ESTIMATES
# ------------------------------------------------------------

cat("\nAGE-SPECIFIC WEIGHTED ESTIMATES\n")
cat("-------------------------------\n\n")

print(
  transform(
    weighted_results,
    Weighted_Proportion = round(Weighted_Proportion, 8),
    Standard_Error = round(Standard_Error, 8),
    CI_Lower = round(CI_Lower, 8),
    CI_Upper = round(CI_Upper, 8)
  ),
  row.names = FALSE
)


# ------------------------------------------------------------
# DISPLAY SIGNIFICANCE TESTS
# ------------------------------------------------------------

cat("\nAGE SUBGROUP SIGNIFICANCE TESTS\n")
cat("-------------------------------\n\n")

print(
  transform(
    test_results,
    F_statistic = round(F_statistic, 8),
    P_value = signif(P_value, 10)
  ),
  row.names = FALSE
)


# ------------------------------------------------------------
# COMPARE WEIGHTED ESTIMATES
# ------------------------------------------------------------

if (file.exists(original_weighted)) {

  original <- read.csv(original_weighted)

  comparison <- merge(
    weighted_results,
    original,
    by = c("Age_Group", "Outcome"),
    suffixes = c("_Domain", "_Original")
  )

  comparison$Estimate_Difference <-
    comparison$Weighted_Proportion_Domain -
    comparison$Weighted_Proportion_Original

  comparison$SE_Difference <-
    comparison$Standard_Error_Domain -
    comparison$Standard_Error_Original

  cat("\nWEIGHTED ESTIMATE COMPARISON\n")
  cat("----------------------------\n\n")

  print(
    comparison[
      c(
        "Age_Group",
        "Outcome",
        "Estimate_Difference",
        "SE_Difference"
      )
    ],
    row.names = FALSE
  )
}


# ------------------------------------------------------------
# COMPARE SIGNIFICANCE TESTS
# ------------------------------------------------------------

if (file.exists(original_tests)) {

  original <- read.csv(original_tests)

  comparison <- merge(
    test_results,
    original,
    by = c("Subgroup", "Outcome"),
    suffixes = c("_Domain", "_Original")
  )

  comparison$P_Value_Difference <-
    comparison$P_value_Domain -
    comparison$P_value_Original

  cat("\nSIGNIFICANCE TEST COMPARISON\n")
  cat("----------------------------\n\n")

  print(
    comparison[
      c(
        "Subgroup",
        "Outcome",
        "P_value_Domain",
        "P_value_Original",
        "P_Value_Difference"
      )
    ],
    row.names = FALSE
  )
}


# ------------------------------------------------------------
# SAVE RESULTS
# ------------------------------------------------------------

write.csv(
  weighted_results,
  weighted_output,
  row.names = FALSE
)

write.csv(
  test_results,
  test_output,
  row.names = FALSE
)

cat("\nSAVED FILES\n")
cat("-----------\n")
cat(weighted_output, "\n")
cat(test_output, "\n")

cat("\nDOMAIN-BASED AGE ANALYSIS COMPLETED SUCCESSFULLY\n")
