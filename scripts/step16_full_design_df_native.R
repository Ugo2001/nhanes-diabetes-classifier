
library(survey)

options(survey.lonely.psu = "adjust")

# ============================================================
# STEP 16: FULL DESIGN-DF INFERENCE SENSITIVITY ANALYSIS
#
# Native survey-package DF controls:
#   Coefficients: summary.svyglm(df.resid = survey_df)
#   Omnibus tests: regTermTest(df = survey_df)
#
# Original model specifications and samples are preserved.
# ============================================================


# ============================================================
# 1. FILE PATHS
# ============================================================

input_file <- file.path(
  "data",
  "processed",
  "nhanes_reconstructed_fasting_design_base.csv"
)

output_dir <- file.path(
  "results",
  "step16_full_design_df_native"
)

coefficient_output <- file.path(
  output_dir,
  "step16_full_design_df_adjusted_odds_ratios.csv"
)

primary_output <- file.path(
  output_dir,
  "step16_full_design_df_primary_significance.csv"
)

sensitivity_output <- file.path(
  output_dir,
  "step16_full_design_df_sensitivity_significance.csv"
)

validation_output <- file.path(
  output_dir,
  "step16_full_design_df_model_validation.csv"
)


# ============================================================
# 2. LOAD AND VALIDATE SOURCE DATA
# ============================================================

if (!file.exists(input_file)) {
  stop("Input file not found: ", input_file)
}

data <- read.csv(
  input_file,
  stringsAsFactors = FALSE
)

required_columns <- c(
  "SEQN",
  "SDMVPSU",
  "SDMVSTRA",
  "WTSAF2YR",
  "Analytical_Domain",
  "RIAGENDR",
  "RIDAGEYR",
  "BMXBMI",
  "A1C_Class",
  "FPG_Class"
)

missing_columns <- setdiff(
  required_columns,
  names(data)
)

if (length(missing_columns) > 0) {
  stop(
    "Missing required columns: ",
    paste(missing_columns, collapse = ", ")
  )
}

cat("\nSOURCE DATA VALIDATION\n")
cat("======================\n")

cat("Total records:", nrow(data), "\n")

if (nrow(data) != 2711) {
  stop("Expected 2711 survey design-base records.")
}

if (anyNA(data$SEQN) || anyDuplicated(data$SEQN)) {
  stop("SEQN is missing or contains duplicate records.")
}

if (anyNA(data$SDMVPSU) || anyNA(data$SDMVSTRA)) {
  stop("Missing survey design variables.")
}

if (
  anyNA(data$WTSAF2YR) ||
  any(data$WTSAF2YR <= 0)
) {
  stop("Invalid fasting survey weights.")
}

if (
  anyNA(data$Analytical_Domain) ||
  !all(data$Analytical_Domain %in% c(0, 1))
) {
  stop("Invalid analytical-domain indicator.")
}

if (sum(data$Analytical_Domain == 1) != 2292) {
  stop("Expected 2292 analytical-domain participants.")
}


# ============================================================
# 3. RECONSTRUCT PREDICTOR VARIABLES
# ============================================================

data$Sex <- factor(
  data$RIAGENDR,
  levels = c(2, 1),
  labels = c("Female", "Male")
)

data$Age_Group <- cut(
  data$RIDAGEYR,
  breaks = c(20, 40, 60, Inf),
  right = FALSE,
  labels = c("20-39", "40-59", "60+")
)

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


# ============================================================
# 4. CONSTRUCT FULL SURVEY DESIGN
# ============================================================

full_design <- svydesign(
  ids = ~SDMVPSU,
  strata = ~SDMVSTRA,
  weights = ~WTSAF2YR,
  nest = TRUE,
  data = data
)


# ============================================================
# 5. APPLY ADULT ANALYTICAL DOMAIN
# ============================================================

adult_design <- subset(
  full_design,
  Analytical_Domain == 1
)

adult_data <- adult_design$variables

cat("\nADULT DOMAIN VALIDATION\n")
cat("=======================\n")

cat(
  "Adult analytical participants:",
  nrow(adult_data),
  "\n"
)

cat(
  "Survey degrees of freedom:",
  degf(adult_design),
  "\n"
)

if (nrow(adult_data) != 2292) {
  stop("Unexpected adult analytical-domain sample size.")
}

if (degf(adult_design) != 15) {
  stop("Unexpected adult survey degrees of freedom.")
}


# ============================================================
# 6. VALIDATE PREDICTOR DISTRIBUTIONS
# ============================================================

if (
  anyNA(adult_data$Sex) ||
  anyNA(adult_data$Age_Group)
) {
  stop("Missing or unexpected Sex/Age_Group values.")
}

if (sum(adult_data$Sex == "Female") != 1198) {
  stop("Unexpected female participant count.")
}

if (sum(adult_data$Sex == "Male") != 1094) {
  stop("Unexpected male participant count.")
}

expected_age_counts <- c(
  "20-39" = 686,
  "40-59" = 741,
  "60+" = 865
)

observed_age_counts <- table(
  factor(
    adult_data$Age_Group,
    levels = names(expected_age_counts)
  )
)

if (!identical(
  as.integer(observed_age_counts),
  as.integer(expected_age_counts)
)) {
  stop("Age-group distribution does not match validation counts.")
}

expected_bmi_counts <- c(
  "Underweight" = 30,
  "Normal weight" = 563,
  "Overweight" = 725,
  "Obesity" = 937
)

observed_bmi_counts <- table(
  factor(
    adult_data$BMI_Category,
    levels = names(expected_bmi_counts)
  )
)

if (!identical(
  as.integer(observed_bmi_counts),
  as.integer(expected_bmi_counts)
)) {
  stop("BMI-category distribution does not match validation counts.")
}

if (sum(is.na(adult_data$BMI_Category)) != 37) {
  stop("Expected 37 missing BMI observations.")
}


# ============================================================
# 7. VALIDATE GLYCAEMIC CLASSIFICATIONS
# ============================================================

class_levels <- c(
  "Normal",
  "Prediabetes",
  "Diabetes"
)

if (
  anyNA(adult_data$A1C_Class) ||
  anyNA(adult_data$FPG_Class) ||
  any(!adult_data$A1C_Class %in% class_levels) ||
  any(!adult_data$FPG_Class %in% class_levels)
) {
  stop("Missing or unexpected glycaemic classification.")
}


# ============================================================
# 8. RECONSTRUCT CLASSIFICATION SCORES
# ============================================================

adult_data$A1C_Score <- match(
  adult_data$A1C_Class,
  class_levels
)

adult_data$FPG_Score <- match(
  adult_data$FPG_Class,
  class_levels
)


# ============================================================
# 9. RECONSTRUCT BINARY OUTCOMES
# ============================================================

adult_data$Disagreement <- as.numeric(
  adult_data$A1C_Score != adult_data$FPG_Score
)

adult_data$FPG_Higher <- as.numeric(
  adult_data$FPG_Score > adult_data$A1C_Score
)

adult_data$A1C_Higher <- as.numeric(
  adult_data$A1C_Score > adult_data$FPG_Score
)


# ============================================================
# 10. VALIDATE RECONSTRUCTED OUTCOMES
# ============================================================

expected_outcomes <- list(
  Disagreement = c("0" = 1410, "1" = 882),
  FPG_Higher = c("0" = 1621, "1" = 671),
  A1C_Higher = c("0" = 2081, "1" = 211)
)

for (outcome in names(expected_outcomes)) {

  observed <- table(
    factor(
      adult_data[[outcome]],
      levels = c(0, 1)
    )
  )

  expected <- expected_outcomes[[outcome]]

  if (!identical(
    as.integer(observed),
    as.integer(expected)
  )) {
    stop(
      "Reconstructed outcome counts do not match: ",
      outcome
    )
  }
}

if (
  anyNA(adult_data$Disagreement) ||
  anyNA(adult_data$FPG_Higher) ||
  anyNA(adult_data$A1C_Higher)
) {
  stop("Missing binary outcome values.")
}


# ============================================================
# 11. SET FACTOR REFERENCE CATEGORIES
# ============================================================

adult_data$Sex <- factor(
  adult_data$Sex,
  levels = c("Female", "Male")
)

adult_data$Age_Group <- factor(
  adult_data$Age_Group,
  levels = c("20-39", "40-59", "60+")
)

adult_data$BMI_Category <- factor(
  adult_data$BMI_Category,
  levels = c(
    "Normal weight",
    "Underweight",
    "Overweight",
    "Obesity"
  )
)


# ============================================================
# 12. UPDATE ADULT SURVEY DESIGN
# ============================================================

adult_design <- update(
  adult_design,
  Disagreement = adult_data$Disagreement,
  FPG_Higher = adult_data$FPG_Higher,
  A1C_Higher = adult_data$A1C_Higher,
  Sex = adult_data$Sex,
  Age_Group = adult_data$Age_Group,
  BMI_Category = adult_data$BMI_Category
)


# ============================================================
# 13. CREATE BMI COMPLETE-CASE DESIGN
# ============================================================

complete_design <- subset(
  adult_design,
  !is.na(BMI_Category)
)

cat("\nREGRESSION SAMPLE VALIDATION\n")
cat("============================\n")

cat(
  "Adult analytical sample:",
  nrow(adult_design$variables),
  "\n"
)

cat(
  "BMI complete-case sample:",
  nrow(complete_design$variables),
  "\n"
)

cat(
  "Adult survey degrees of freedom:",
  degf(adult_design),
  "\n"
)

cat(
  "Complete-case survey degrees of freedom:",
  degf(complete_design),
  "\n"
)

if (nrow(complete_design$variables) != 2255) {
  stop("Expected 2255 BMI complete-case participants.")
}

if (degf(complete_design) != 15) {
  stop("Unexpected complete-case survey degrees of freedom.")
}

cat("\nCOMPLETE-CASE BMI DISTRIBUTION\n")
print(
  table(complete_design$variables$BMI_Category)
)


# ============================================================
# 14. DEFINE ORIGINAL MODEL SPECIFICATIONS
# ============================================================

model_specifications <- list(

  Disagreement_Primary = list(
    outcome = "Disagreement",
    role = "Primary",
    formula = Disagreement ~ Sex + Age_Group + BMI_Category,
    predictors = c("Sex", "Age_Group", "BMI_Category"),
    design = complete_design
  ),

  FPG_Higher_Primary = list(
    outcome = "FPG_Higher",
    role = "Primary",
    formula = FPG_Higher ~ Sex + Age_Group + BMI_Category,
    predictors = c("Sex", "Age_Group", "BMI_Category"),
    design = complete_design
  ),

  A1C_Higher_Primary = list(
    outcome = "A1C_Higher",
    role = "Primary",
    formula = A1C_Higher ~ Sex + Age_Group,
    predictors = c("Sex", "Age_Group"),
    design = adult_design
  ),

  Disagreement_Sensitivity = list(
    outcome = "Disagreement",
    role = "Sensitivity",
    formula = Disagreement ~ Sex + Age_Group,
    predictors = c("Sex", "Age_Group"),
    design = adult_design
  ),

  FPG_Higher_Sensitivity = list(
    outcome = "FPG_Higher",
    role = "Sensitivity",
    formula = FPG_Higher ~ Sex + Age_Group,
    predictors = c("Sex", "Age_Group"),
    design = adult_design
  ),

  Disagreement_CompleteCase_NoBMI_Sensitivity = list(
    outcome = "Disagreement",
    role = "Sensitivity",
    formula = Disagreement ~ Sex + Age_Group,
    predictors = c("Sex", "Age_Group"),
    design = complete_design
  ),

  FPG_Higher_CompleteCase_NoBMI_Sensitivity = list(
    outcome = "FPG_Higher",
    role = "Sensitivity",
    formula = FPG_Higher ~ Sex + Age_Group,
    predictors = c("Sex", "Age_Group"),
    design = complete_design
  ),

  A1C_Higher_Sensitivity = list(
    outcome = "A1C_Higher",
    role = "Sensitivity",
    formula = A1C_Higher ~ Sex + Age_Group,
    predictors = c("Sex", "Age_Group"),
    design = complete_design
  )
)


# ============================================================
# 15. INITIALIZE RESULT COLLECTIONS
# ============================================================

coefficient_results <- list()
primary_omnibus_results <- list()
sensitivity_omnibus_results <- list()
model_validation <- list()


# ============================================================
# 16. FIT MODELS AND APPLY NATIVE DF INFERENCE
# ============================================================

for (model_id in names(model_specifications)) {

  specification <- model_specifications[[model_id]]

  outcome <- specification$outcome
  role <- specification$role
  formula <- specification$formula
  predictors <- specification$predictors
  current_design <- specification$design

  model_data <- current_design$variables

  expected_variables <- c(
    outcome,
    predictors
  )

  if (
    any(!complete.cases(
      model_data[, expected_variables, drop = FALSE]
    ))
  ) {
    stop(
      "Missing model variables detected in ",
      model_id
    )
  }

  sample_size <- nrow(model_data)
  survey_df <- degf(current_design)

  if (survey_df != 15) {
    stop(
      "Expected design DF of 15 for ",
      model_id
    )
  }

  cat("\n====================================\n")
  cat("MODEL:", model_id, "\n")
  cat("OUTCOME:", outcome, "\n")
  cat("ROLE:", role, "\n")
  cat("SAMPLE SIZE:", sample_size, "\n")
  cat("SURVEY DF:", survey_df, "\n")
  cat("====================================\n")

  model <- svyglm(
    formula,
    design = current_design,
    family = quasibinomial()
  )

  model_df <- df.residual(model)

  beta <- coef(model)

  standard_errors <- sqrt(
    diag(vcov(model))
  )

  # Native coefficient inference using full design DF.
  inference_df <- survey_df

  model_summary <- summary(
    model,
    df.resid = inference_df
  )

  print(model_summary)


  # ----------------------------------------------------------
  # NUMERICAL VALIDATION
  # ----------------------------------------------------------

  if (
    any(!is.finite(beta)) ||
    any(!is.finite(standard_errors)) ||
    any(standard_errors <= 0)
  ) {
    stop(
      "Invalid or non-finite model estimates for ",
      model_id
    )
  }

  if (
    length(beta) != length(standard_errors) ||
    anyNA(names(beta))
  ) {
    stop(
      "Coefficient and standard-error structure invalid for ",
      model_id
    )
  }

  coefficient_matrix <- model_summary$coefficients

  required_summary_columns <- c(
    "Estimate",
    "Std. Error",
    "Pr(>|t|)"
  )

  if (
    !all(required_summary_columns %in%
         colnames(coefficient_matrix))
  ) {
    stop(
      "Unexpected summary coefficient structure for ",
      model_id
    )
  }

  if (
    any(!is.finite(coefficient_matrix[, "Pr(>|t|)"]))
  ) {
    stop(
      "Invalid coefficient p-values for ",
      model_id
    )
  }


  # ----------------------------------------------------------
  # MODEL VALIDATION RECORD
  # ----------------------------------------------------------

  model_validation[[model_id]] <- data.frame(
    Model_ID = model_id,
    Outcome = outcome,
    Role = role,
    Sample_Size = sample_size,
    Survey_DF = survey_df,
    Residual_DF = model_df,
    Inference_DF = inference_df,
    Number_of_Coefficients = length(beta),
    All_Estimates_Finite = all(is.finite(beta)),
    All_SEs_Finite = all(is.finite(standard_errors))
  )


  # ----------------------------------------------------------
  # ADJUSTED ODDS RATIOS AND 95% CONFIDENCE INTERVALS
  # ----------------------------------------------------------

  critical_value <- qt(
    0.975,
    df = inference_df
  )

  coefficient_table <- data.frame(
    Model_ID = model_id,
    Outcome = outcome,
    Role = role,
    Term = names(beta),
    Log_Odds_Ratio = as.numeric(beta),
    SE = as.numeric(standard_errors),
    Odds_Ratio = exp(as.numeric(beta)),
    CI_Lower = exp(
      as.numeric(beta) -
        critical_value * as.numeric(standard_errors)
    ),
    CI_Upper = exp(
      as.numeric(beta) +
        critical_value * as.numeric(standard_errors)
    ),
    p_value = as.numeric(
      coefficient_matrix[names(beta), "Pr(>|t|)"]
    ),
    Model_DF = inference_df,
    Sample_Size = sample_size
  )

  coefficient_table <- coefficient_table[
    coefficient_table$Term != "(Intercept)",
    ,
    drop = FALSE
  ]

  coefficient_results[[model_id]] <- coefficient_table


  # ----------------------------------------------------------
  # PREDICTOR-LEVEL OMNIBUS WALD TESTS
  # ----------------------------------------------------------

  for (predictor in predictors) {

    test <- regTermTest(
      model,
      as.formula(paste("~", predictor)),
      method = "Wald",
      df = survey_df
    )

    result <- data.frame(
      Model_ID = model_id,
      Outcome = outcome,
      Role = role,
      Predictor = predictor,
      F_statistic = as.numeric(test$Ftest),
      Numerator_df = as.numeric(test$df),
      Denominator_df = as.numeric(test$ddf),
      p_value = as.numeric(test$p),
      Sample_Size = sample_size
    )

    if (role == "Primary") {

      primary_omnibus_results[[
        paste(model_id, predictor, sep = "_")
      ]] <- result

    } else {

      sensitivity_omnibus_results[[
        paste(model_id, predictor, sep = "_")
      ]] <- result

    }
  }
}


# ============================================================
# 17. COMBINE COEFFICIENT RESULTS
# ============================================================

coefficient_results <- do.call(
  rbind,
  coefficient_results
)

rownames(coefficient_results) <- NULL


# ============================================================
# 18. COMBINE PRIMARY OMNIBUS RESULTS
# ============================================================

primary_omnibus_results <- do.call(
  rbind,
  primary_omnibus_results
)

rownames(primary_omnibus_results) <- NULL

if (nrow(primary_omnibus_results) != 8) {
  stop("Expected exactly eight primary omnibus tests.")
}

primary_omnibus_results$p_adjusted_Holm <- p.adjust(
  primary_omnibus_results$p_value,
  method = "holm"
)

primary_omnibus_results$Significant_After_Holm <-
  primary_omnibus_results$p_adjusted_Holm < 0.05


# ============================================================
# 19. COMBINE SENSITIVITY OMNIBUS RESULTS
# ============================================================

sensitivity_omnibus_results <- do.call(
  rbind,
  sensitivity_omnibus_results
)

rownames(sensitivity_omnibus_results) <- NULL


# ============================================================
# 20. COMBINE MODEL VALIDATION RESULTS
# ============================================================

model_validation <- do.call(
  rbind,
  model_validation
)

rownames(model_validation) <- NULL


# ============================================================
# 21. FINAL MODEL VALIDATION
# ============================================================

if (nrow(model_validation) != 8) {
  stop("Expected exactly eight fitted models.")
}

if (
  any(!model_validation$All_Estimates_Finite) ||
  any(!model_validation$All_SEs_Finite)
) {
  stop("One or more models failed numerical validation.")
}

if (
  any(model_validation$Inference_DF != 15)
) {
  stop("Not all models used the intended inference DF.")
}

if (
  any(primary_omnibus_results$Denominator_df != 15) ||
  any(sensitivity_omnibus_results$Denominator_df != 15)
) {
  stop("One or more omnibus tests did not use denominator DF 15.")
}

if (
  nrow(coefficient_results) == 0 ||
  nrow(primary_omnibus_results) != 8 ||
  nrow(sensitivity_omnibus_results) != 10
) {
  stop("One or more final result tables are incomplete.")
}


# ============================================================
# 22. DISPLAY MODEL SAMPLE SIZES AND DF
# ============================================================

cat("\nMODEL SAMPLE-SIZE AND DF CHECK\n")
cat("==============================\n")

print(
  model_validation[
    ,
    c(
      "Model_ID",
      "Role",
      "Sample_Size",
      "Survey_DF",
      "Residual_DF",
      "Inference_DF"
    )
  ],
  row.names = FALSE
)


# ============================================================
# 23. SAVE RESULTS TO A NEW DIRECTORY
# ============================================================

dir.create(
  output_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

write.csv(
  coefficient_results,
  coefficient_output,
  row.names = FALSE
)

write.csv(
  primary_omnibus_results,
  primary_output,
  row.names = FALSE
)

write.csv(
  sensitivity_omnibus_results,
  sensitivity_output,
  row.names = FALSE
)

write.csv(
  model_validation,
  validation_output,
  row.names = FALSE
)


# ============================================================
# 24. DISPLAY FINAL RESULTS
# ============================================================

cat("\nMODEL VALIDATION\n")
cat("================\n")

print(
  model_validation,
  row.names = FALSE
)

cat("\nALL ADJUSTED ODDS RATIOS\n")
cat("========================\n")

print(
  coefficient_results,
  row.names = FALSE
)

cat("\nPRIMARY OMNIBUS TESTS WITH HOLM CORRECTION\n")
cat("==========================================\n")

print(
  primary_omnibus_results,
  row.names = FALSE
)

cat("\nSENSITIVITY OMNIBUS TESTS\n")
cat("=========================\n")

print(
  sensitivity_omnibus_results,
  row.names = FALSE
)


# ============================================================
# 25. COMPLETION
# ============================================================

cat("\nFULL DESIGN-DF OUTPUT FILES\n")
cat("===========================\n")

cat(coefficient_output, "\n")
cat(primary_output, "\n")
cat(sensitivity_output, "\n")
cat(validation_output, "\n")

cat("\nFULL DESIGN-DF SENSITIVITY ANALYSIS COMPLETED\n")
