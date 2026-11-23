
library(survey)

options(survey.lonely.psu = "adjust")

# File paths
data_file <- "data/processed/nhanes_reconstructed_fasting_design_base.csv"

output_file <- "results/reconstructed_survey_agreement_domain.csv"

original_file <- "results/reconstructed_survey_agreement.csv"


# Load the full positive-weight design base
df <- read.csv(data_file)

cat("NHANES DOMAIN-BASED SURVEY AGREEMENT ANALYSIS\n")
cat("============================================\n\n")

# Validate design-base data
if (nrow(df) != 2711) {
  stop("Expected 2,711 design-base participants.")
}

if (length(unique(df$SEQN)) != 2711) {
  stop("Participant identifiers are not unique.")
}

if (any(is.na(df$WTSAF2YR)) || any(df$WTSAF2YR <= 0)) {
  stop("Invalid fasting subsample weights detected.")
}

if (any(is.na(df$SDMVSTRA)) || any(is.na(df$SDMVPSU))) {
  stop("Missing survey design variables detected.")
}

if (sum(df$Analytical_Domain == 1) != 2292) {
  stop("Expected 2,292 analytical-domain participants.")
}


# Construct survey design BEFORE applying the analytical domain
design <- svydesign(
  id = ~SDMVPSU,
  strata = ~SDMVSTRA,
  weights = ~WTSAF2YR,
  nest = TRUE,
  data = df
)


# Apply the adult complete-laboratory analytical domain
domain_design <- subset(
  design,
  Analytical_Domain == 1
)


# Validate survey design
cat("DESIGN VALIDATION\n")
cat("-----------------\n")

cat("Full design-base participants:", nrow(df), "\n")

cat(
  "Analytical-domain participants:",
  sum(df$Analytical_Domain == 1),
  "\n"
)

cat("Full design degrees of freedom:", degf(design), "\n")

cat(
  "Domain design degrees of freedom:",
  degf(domain_design),
  "\n\n"
)


# Estimate weighted proportions within the domain
estimates <- svymean(
  ~Agreement + FPG_Higher + A1C_Higher,
  design = domain_design
)


# Calculate confidence intervals
confidence_intervals <- confint(estimates)


# Assemble results
results <- data.frame(
  Outcome = names(coef(estimates)),
  Weighted_Proportion = as.numeric(coef(estimates)),
  Standard_Error = as.numeric(SE(estimates)),
  CI_Lower = confidence_intervals[, 1],
  CI_Upper = confidence_intervals[, 2]
)


cat("DOMAIN-BASED WEIGHTED ESTIMATES\n")
cat("------------------------------\n\n")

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


# Compare with the original reconstructed estimates
if (file.exists(original_file)) {

  original <- read.csv(original_file)

  comparison <- merge(
    results,
    original,
    by = "Outcome",
    suffixes = c("_Domain", "_Original")
  )

  comparison$Estimate_Difference <-
    comparison$Weighted_Proportion_Domain -
    comparison$Weighted_Proportion_Original

  comparison$SE_Difference <-
    comparison$Standard_Error_Domain -
    comparison$Standard_Error_Original

  cat("\nCOMPARISON WITH ORIGINAL ANALYSIS\n")
  cat("---------------------------------\n\n")

  print(
    transform(
      comparison,
      Weighted_Proportion_Domain =
        round(Weighted_Proportion_Domain, 8),
      Weighted_Proportion_Original =
        round(Weighted_Proportion_Original, 8),
      Estimate_Difference =
        round(Estimate_Difference, 8),
      Standard_Error_Domain =
        round(Standard_Error_Domain, 8),
      Standard_Error_Original =
        round(Standard_Error_Original, 8),
      SE_Difference =
        round(SE_Difference, 8)
    ),
    row.names = FALSE
  )

} else {

  cat("\nOriginal results file not found; comparison skipped.\n")

}


# Save the new results separately
dir.create("results", showWarnings = FALSE)

write.csv(
  results,
  output_file,
  row.names = FALSE
)

cat("\nNew results saved to:\n")
cat(output_file, "\n")

cat("\nDOMAIN-BASED ANALYSIS COMPLETED\n")
