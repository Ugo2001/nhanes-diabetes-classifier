
# STEP 15: PAIRWISE AGE-GROUP COMPARISONS FOR A1C_HIGHER
#
# Reconstructed from the original Step 15 methodology.
# Uses the full fasting survey design base and then subsets
# to the verified adult complete-laboratory analytical domain.

library(survey)

options(survey.lonely.psu = "adjust")

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

data <- read.csv(
  "data/processed/nhanes_reconstructed_fasting_design_base.csv"
)

cat("\nSTEP 15: PAIRWISE AGE-GROUP COMPARISONS\n")
cat("=======================================\n")

cat("Full survey design records:", nrow(data), "\n")

# ------------------------------------------------------------
# 2. VALIDATE REQUIRED VARIABLES
# ------------------------------------------------------------

required_columns <- c(
  "SEQN",
  "SDMVPSU",
  "SDMVSTRA",
  "WTSAF2YR",
  "RIDAGEYR",
  "Analytical_Domain",
  "A1C_Higher"
)

missing_columns <- setdiff(required_columns, names(data))

if (length(missing_columns) > 0) {
  stop(
    "Missing required columns: ",
    paste(missing_columns, collapse = ", ")
  )
}

if (anyNA(data[, c(
  "SEQN",
  "SDMVPSU",
  "SDMVSTRA",
  "WTSAF2YR",
  "RIDAGEYR",
  "Analytical_Domain"
)])) {
  stop("Missing values detected in required design or domain variables.")
}

if (any(data$WTSAF2YR <= 0)) {
  stop("Non-positive fasting survey weights detected.")
}

if (!all(data$Analytical_Domain %in% c(0, 1))) {
  stop("Analytical_Domain must contain only 0 and 1.")
}

# ------------------------------------------------------------
# 3. CONSTRUCT AGE GROUPS
# ------------------------------------------------------------

data$Age_Group <- cut(
  data$RIDAGEYR,
  breaks = c(19, 39, 59, Inf),
  labels = c("20-39", "40-59", "60+"),
  right = TRUE
)

data$Age_Group <- factor(
  data$Age_Group,
  levels = c("20-39", "40-59", "60+")
)

# ------------------------------------------------------------
# 4. VALIDATE ANALYTICAL DOMAIN
# ------------------------------------------------------------

expected_domain <- (
  data$RIDAGEYR >= 20 &
  !is.na(data$LBXGH) &
  !is.na(data$LBXGLU) &
  data$WTSAF2YR > 0
)

if (!all(data$Analytical_Domain == as.integer(expected_domain))) {
  stop("Analytical_Domain does not match the verified domain definition.")
}

if (sum(data$Analytical_Domain == 1) != 2292) {
  stop("Unexpected analytical-domain sample size.")
}

if (anyNA(data$A1C_Higher[data$Analytical_Domain == 1])) {
  stop("Missing A1C_Higher values inside the analytical domain.")
}

# Ensure the outcome is numeric 0/1.
data$A1C_Higher <- as.numeric(
  as.character(data$A1C_Higher)
)

if (!all(data$A1C_Higher[data$Analytical_Domain == 1] %in% c(0, 1))) {
  stop("A1C_Higher must be coded as 0 or 1.")
}

cat("Verified analytical-domain records:",
    sum(data$Analytical_Domain == 1), "\n")

cat("\nAGE-GROUP COUNTS\n")
print(
  table(
    data$Age_Group[data$Analytical_Domain == 1],
    useNA = "ifany"
  )
)

# ------------------------------------------------------------
# 5. CREATE FULL COMPLEX SURVEY DESIGN
# ------------------------------------------------------------

full_design <- svydesign(
  ids = ~SDMVPSU,
  strata = ~SDMVSTRA,
  weights = ~WTSAF2YR,
  nest = TRUE,
  data = data
)

# Subset the survey design to the analytical domain.
domain_design <- subset(
  full_design,
  Analytical_Domain == 1
)

cat("\nSURVEY DESIGN\n")
cat("Domain observations:", nrow(domain_design$variables), "\n")
cat("Survey design degrees of freedom:", degf(domain_design), "\n")

# ------------------------------------------------------------
# 6. FIT SURVEY-WEIGHTED LOGISTIC REGRESSION
# ------------------------------------------------------------

model <- svyglm(
  A1C_Higher ~ Age_Group,
  design = domain_design,
  family = quasibinomial()
)

cat("\nMODEL SUMMARY\n")
print(summary(model))

# ------------------------------------------------------------
# 7. EXTRACT COEFFICIENTS AND COVARIANCE MATRIX
# ------------------------------------------------------------

coefficients <- coef(model)
covariance_matrix <- vcov(model)

coefficient_names <- names(coefficients)

term_40_59 <- "Age_Group40-59"
term_60_plus <- "Age_Group60+"

if (!all(c(term_40_59, term_60_plus) %in% coefficient_names)) {
  stop(
    "Expected age-group coefficients were not found. Available coefficients: ",
    paste(coefficient_names, collapse = ", ")
  )
}

# ------------------------------------------------------------
# 8. DEFINE THE THREE PAIRWISE CONTRASTS
# ------------------------------------------------------------

contrast_matrix <- rbind(
  "20-39 vs 40-59" = c(
    0,
    -1,
    0
  ),
  "20-39 vs 60+" = c(
    0,
    0,
    -1
  ),
  "40-59 vs 60+" = c(
    0,
    1,
    -1
  )
)

# Align contrast columns with the model coefficients.
contrast_matrix <- matrix(
  0,
  nrow = 3,
  ncol = length(coefficients),
  dimnames = list(
    c(
      "20-39 vs 40-59",
      "20-39 vs 60+",
      "40-59 vs 60+"
    ),
    coefficient_names
  )
)

contrast_matrix["20-39 vs 40-59", term_40_59] <- -1
contrast_matrix["20-39 vs 60+", term_60_plus] <- -1
contrast_matrix["40-59 vs 60+", term_40_59] <- 1
contrast_matrix["40-59 vs 60+", term_60_plus] <- -1

# ------------------------------------------------------------
# 9. CALCULATE CONTRAST ESTIMATES
# ------------------------------------------------------------

design_df <- degf(domain_design)

if (design_df <= 0) {
  stop("Invalid survey design degrees of freedom.")
}

critical_t <- qt(
  0.975,
  df = design_df
)

results <- lapply(
  seq_len(nrow(contrast_matrix)),
  function(i) {

    contrast <- contrast_matrix[i, ]

    estimate <- sum(
      contrast * coefficients
    )

    variance <- as.numeric(
      t(contrast) %*%
        covariance_matrix %*%
        contrast
    )

    standard_error <- sqrt(variance)

    if (!is.finite(standard_error) || standard_error <= 0) {
      stop("Invalid standard error for contrast: ",
           rownames(contrast_matrix)[i])
    }

    t_statistic <- estimate / standard_error

    p_value <- 2 * pt(
      abs(t_statistic),
      df = design_df,
      lower.tail = FALSE
    )

    ci_lower <- estimate - critical_t * standard_error
    ci_upper <- estimate + critical_t * standard_error

    data.frame(
      Contrast = rownames(contrast_matrix)[i],
      Log_Odds_Ratio = estimate,
      Standard_Error = standard_error,
      t_statistic = t_statistic,
      Degrees_of_Freedom = design_df,
      P_value = p_value,
      CI_Lower_Log_Odds = ci_lower,
      CI_Upper_Log_Odds = ci_upper
    )
  }
)

results <- do.call(rbind, results)

# ------------------------------------------------------------
# 10. APPLY HOLM CORRECTION TO THE THREE PAIRWISE TESTS
# ------------------------------------------------------------

results$Holm_Adjusted_P_value <- p.adjust(
  results$P_value,
  method = "holm"
)

results$Raw_Significant <- results$P_value < 0.05

results$Holm_Significant <-
  results$Holm_Adjusted_P_value < 0.05

# ------------------------------------------------------------
# 11. CONVERT LOG ODDS RATIOS TO ODDS RATIOS
# ------------------------------------------------------------

results$Odds_Ratio <- exp(
  results$Log_Odds_Ratio
)

results$OR_CI_Lower <- exp(
  results$CI_Lower_Log_Odds
)

results$OR_CI_Upper <- exp(
  results$CI_Upper_Log_Odds
)

# ------------------------------------------------------------
# 12. DISPLAY RESULTS
# ------------------------------------------------------------

cat("\nPAIRWISE AGE-GROUP COMPARISONS\n")
cat("==============================\n")

print(
  results,
  row.names = FALSE,
  digits = 8
)

cat("\nSUMMARY\n")
cat("=======\n")

cat("Number of pairwise comparisons:", nrow(results), "\n")

cat(
  "Raw significant comparisons:",
  sum(results$Raw_Significant),
  "\n"
)

cat(
  "Holm-adjusted significant comparisons:",
  sum(results$Holm_Significant),
  "\n"
)

# ------------------------------------------------------------
# 13. SAVE RESULTS
# ------------------------------------------------------------

output_file <- paste0(
  "results/",
  "reconstructed_step15_pairwise_age_comparisons.csv"
)

write.csv(
  results,
  output_file,
  row.names = FALSE
)

cat("\nSaved output:\n")
cat(output_file, "\n")

cat("\nSTEP 15 RECONSTRUCTION COMPLETED\n")
