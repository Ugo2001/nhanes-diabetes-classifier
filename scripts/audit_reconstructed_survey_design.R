
library(survey)

options(survey.lonely.psu = "adjust")

data_file <- "data/processed/nhanes_reconstructed_adult_complete_lab.csv"

df <- read.csv(data_file)

cat("RECONSTRUCTED SURVEY DESIGN INPUT AUDIT\n")
cat("=======================================\n\n")

cat("Participants:", nrow(df), "\n")
cat("Unique SEQN:", length(unique(df$SEQN)), "\n")
cat("Missing weights:", sum(is.na(df$WTSAF2YR)), "\n")
cat("Non-positive weights:", sum(df$WTSAF2YR <= 0), "\n")
cat("Missing strata:", sum(is.na(df$SDMVSTRA)), "\n")
cat("Missing PSU:", sum(is.na(df$SDMVPSU)), "\n")

cat("\nStrata:", length(unique(df$SDMVSTRA)), "\n")

cat(
  "Stratum-PSU combinations:",
  length(unique(paste(df$SDMVSTRA, df$SDMVPSU))),
  "\n"
)

cat("\nSURVEY DESIGN CONSTRUCTION\n")
cat("==========================\n")

design <- svydesign(
  id = ~SDMVPSU,
  strata = ~SDMVSTRA,
  weights = ~WTSAF2YR,
  nest = TRUE,
  data = df
)

cat("Survey design constructed successfully.\n")
cat("Survey degrees of freedom:", degf(design), "\n")

cat("\nAUDIT COMPLETED\n")
