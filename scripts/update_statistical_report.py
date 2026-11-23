
from pathlib import Path
import shutil
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "reports"
RESULTS_DIR = ROOT / "results"

SOURCE_REPORT = REPORT_DIR / "nhanes_statistical_analysis_report.docx"
OUTPUT_REPORT = REPORT_DIR / "nhanes_statistical_analysis_report_revised.docx"

FILES = {
    "step15": RESULTS_DIR / "reconstructed_step15_pairwise_age_comparisons.csv",
    "residual_or": RESULTS_DIR / "reconstructed_step16_adjusted_odds_ratios.csv",
    "residual_primary": RESULTS_DIR / "reconstructed_step16_primary_significance.csv",
    "residual_sensitivity": RESULTS_DIR / "reconstructed_step16_sensitivity_significance.csv",
    "full_or": RESULTS_DIR / "step16_full_design_df_native" / "step16_full_design_df_adjusted_odds_ratios.csv",
    "full_validation": RESULTS_DIR / "step16_full_design_df_native" / "step16_full_design_df_model_validation.csv",
    "full_primary": RESULTS_DIR / "step16_full_design_df_native" / "step16_full_design_df_primary_significance.csv",
    "full_sensitivity": RESULTS_DIR / "step16_full_design_df_native" / "step16_full_design_df_sensitivity_significance.csv",
    "residual_validation": RESULTS_DIR / "reconstructed_step16_model_validation.csv",
}

def require_files():
    missing = [str(p) for p in [SOURCE_REPORT, *FILES.values()] if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required report or analysis files are missing:\n" + "\n".join(missing)
        )

def read_csv(key):
    return pd.read_csv(FILES[key])

def fmt(value, digits=4):
    if pd.isna(value):
        return "—"
    return f"{float(value):.{digits}f}"

def fmt_p(value):
    if pd.isna(value):
        return "—"
    value = float(value)
    return "<0.0001" if value < 0.0001 else f"{value:.4f}"

def add_table(doc, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = str(header)
        for run in cell.paragraphs[0].runs:
            run.bold = True

    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

    if widths:
        for row in table.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Inches(width)

    doc.add_paragraph()
    return table

def add_dataframe_table(doc, df, columns, headers=None, formatters=None):
    headers = headers or columns
    formatters = formatters or {}
    rows = []

    for _, record in df.iterrows():
        row = []
        for column in columns:
            value = record[column]
            if column in formatters:
                value = formatters[column](value)
            elif pd.isna(value):
                value = "—"
            row.append(value)
        rows.append(row)

    add_table(doc, headers, rows)

def add_bullet(doc, text):
    doc.add_paragraph(text, style="List Bullet")

def add_model_results(doc, title, odds_ratios, primary, sensitivity, df_label):
    doc.add_heading(title, level=2)

    doc.add_paragraph(
        f"Coefficient-level inference uses {df_label}. "
        "Odds ratios are exponentiated regression coefficients. "
        "Confidence intervals and coefficient p-values use the degrees "
        "of freedom recorded in the corresponding source output."
    )

    doc.add_heading("Adjusted odds ratios", level=3)

    add_dataframe_table(
        doc,
        odds_ratios,
        [
            "Model_ID", "Term", "Sample_Size", "Model_DF",
            "Odds_Ratio", "CI_Lower", "CI_Upper", "p_value"
        ],
        [
            "Model", "Predictor", "n", "DF",
            "Adjusted OR", "95% CI lower", "95% CI upper", "p-value"
        ],
        {
            "Odds_Ratio": lambda x: fmt(x, 3),
            "CI_Lower": lambda x: fmt(x, 3),
            "CI_Upper": lambda x: fmt(x, 3),
            "p_value": fmt_p,
        }
    )

    doc.add_heading("Primary omnibus tests", level=3)

    add_dataframe_table(
        doc,
        primary,
        [
            "Outcome", "Predictor", "Sample_Size", "F_statistic",
            "Numerator_df", "Denominator_df", "p_value",
            "p_adjusted_Holm", "Significant_After_Holm"
        ],
        [
            "Outcome", "Predictor", "n", "F",
            "Numerator DF", "Denominator DF", "Raw p",
            "Holm p", "Significant after Holm"
        ],
        {
            "F_statistic": lambda x: fmt(x, 3),
            "p_value": fmt_p,
            "p_adjusted_Holm": fmt_p,
        }
    )

    doc.add_heading("Sensitivity omnibus tests", level=3)

    add_dataframe_table(
        doc,
        sensitivity,
        [
            "Outcome", "Predictor", "Sample_Size", "F_statistic",
            "Numerator_df", "Denominator_df", "p_value"
        ],
        [
            "Outcome", "Predictor", "n", "F",
            "Numerator DF", "Denominator DF", "p-value"
        ],
        {
            "F_statistic": lambda x: fmt(x, 3),
            "p_value": fmt_p,
        }
    )

def main():
    require_files()

    step15 = read_csv("step15")
    residual_or = read_csv("residual_or")
    residual_primary = read_csv("residual_primary")
    residual_sensitivity = read_csv("residual_sensitivity")
    residual_validation = read_csv("residual_validation")

    full_or = read_csv("full_or")
    full_primary = read_csv("full_primary")
    full_sensitivity = read_csv("full_sensitivity")
    full_validation = read_csv("full_validation")

    # Basic structural checks before editing the document.
    if len(step15) != 3:
        raise ValueError("Step 15 file should contain exactly three age contrasts.")

    if len(residual_validation) != 8 or len(full_validation) != 8:
        raise ValueError("Expected eight model-validation records in each approach.")

    if len(residual_primary) != 8 or len(full_primary) != 8:
        raise ValueError("Expected eight primary omnibus tests in each approach.")

    if not full_validation["Inference_DF"].eq(15).all():
        raise ValueError("Full-design-DF validation does not show DF=15 throughout.")

    if not residual_or["Model_DF"].isin([9, 12]).all():
        raise ValueError("Unexpected residual-DF coefficient inference values.")

    doc = Document(SOURCE_REPORT)

    doc.add_page_break()
    doc.add_heading("13. Pairwise age comparisons", level=1)

    doc.add_paragraph(
        "Pairwise age-group comparisons were conducted for the A1C_Higher "
        "outcome following the age-group omnibus analysis. The three "
        "contrasts were evaluated using 15 degrees of freedom, with "
        "Holm adjustment across the three comparisons."
    )

    add_dataframe_table(
        doc,
        step15,
        [
            "Contrast", "Degrees_of_Freedom", "Odds_Ratio",
            "OR_CI_Lower", "OR_CI_Upper", "P_value",
            "Holm_Adjusted_P_value", "Holm_Significant"
        ],
        [
            "Age contrast", "DF", "OR", "95% CI lower",
            "95% CI upper", "Raw p", "Holm p", "Holm significant"
        ],
        {
            "Odds_Ratio": lambda x: fmt(x, 3),
            "OR_CI_Lower": lambda x: fmt(x, 3),
            "OR_CI_Upper": lambda x: fmt(x, 3),
            "P_value": fmt_p,
            "Holm_Adjusted_P_value": fmt_p,
        }
    )

    significant_age = step15[step15["Holm_Significant"].astype(bool)]
    doc.add_paragraph(
        f"{len(significant_age)} of the three pairwise age comparisons "
        "remained significant after Holm adjustment. The comparisons "
        "and their adjusted p-values are shown above."
    )

    doc.add_heading("14. Multivariable survey-weighted logistic regression", level=1)

    doc.add_paragraph(
        "Multivariable survey-weighted logistic regression was used to "
        "examine associations between sex, age group and BMI category "
        "and the three directional classification outcomes. The binary "
        "outcomes were Disagreement, FPG_Higher and A1C_Higher. Models "
        "were fitted using the complex survey design and a quasibinomial "
        "family. Female, age 20–39 and normal BMI were the reference "
        "categories where those predictors were included."
    )

    doc.add_paragraph(
        "The BMI-adjusted primary models for Disagreement and FPG_Higher "
        "used 2,255 complete cases. The A1C_Higher primary model used "
        "2,292 participants and excluded BMI because of separation in "
        "the BMI-adjusted specification. Sensitivity models examined "
        "alternative samples and specifications."
    )

    doc.add_heading("14.1 Full survey design degrees of freedom", level=2)

    add_model_results(
        doc,
        "Full-design-DF results",
        full_or,
        full_primary,
        full_sensitivity,
        "15 full survey design degrees of freedom for coefficient and "
        "omnibus inference."
    )

    doc.add_heading("14.2 Residual degrees of freedom", level=2)

    add_model_results(
        doc,
        "Residual-DF results",
        residual_or,
        residual_primary,
        residual_sensitivity,
        "model residual degrees of freedom: 9 for BMI-adjusted primary "
        "models and 12 for the other models."
    )

    doc.add_heading("14.3 Model validation", level=2)

    doc.add_paragraph(
        "Both implementations were checked for the expected model count, "
        "sample sizes, survey degrees of freedom, residual degrees of "
        "freedom, finite coefficient estimates and finite standard errors."
    )

    add_dataframe_table(
        doc,
        full_validation,
        [
            "Model_ID", "Sample_Size", "Survey_DF", "Residual_DF",
            "Inference_DF", "Number_of_Coefficients",
            "All_Estimates_Finite", "All_SEs_Finite"
        ],
        [
            "Model", "n", "Survey DF", "Residual DF", "Inference DF",
            "Coefficients", "Finite estimates", "Finite SEs"
        ]
    )

    doc.add_heading("15. Degrees-of-freedom comparison", level=1)

    doc.add_paragraph(
        "Two inferential conventions were evaluated using the same "
        "underlying regression model specifications and analytic samples. "
        "The residual-DF approach used model-specific residual degrees "
        "of freedom for coefficient inference and the default model-based "
        "denominator degrees of freedom for omnibus tests. The alternative "
        "approach used the full survey design degrees of freedom, 15, "
        "for coefficient and omnibus inference."
    )

    add_table(
        doc,
        ["Model group", "Residual DF", "Full design DF"],
        [
            ["BMI-adjusted primary models", "9", "15"],
            ["Other primary and sensitivity models", "12", "15"],
        ]
    )

    doc.add_paragraph(
        "The odds-ratio point estimates and standard errors are based on "
        "the same fitted model specifications. Confidence intervals and "
        "p-values can differ because the reference degrees of freedom "
        "differ."
    )

    doc.add_heading("15.1 Primary Holm-adjusted findings", level=2)

    doc.add_paragraph(
        "Holm correction was applied separately to the eight primary "
        "predictor-level omnibus tests. The same three associations "
        "remained statistically significant under both degrees-of-freedom "
        "approaches. These were sex with Disagreement, sex with "
        "FPG_Higher, and age group with A1C_Higher."
    )

    compare = full_primary.merge(
        residual_primary,
        on=["Outcome", "Predictor"],
        suffixes=("_full", "_residual"),
        validate="one_to_one"
    )

    add_dataframe_table(
        doc,
        compare,
        [
            "Outcome", "Predictor",
            "p_adjusted_Holm_residual", "p_adjusted_Holm_full",
            "Significant_After_Holm_residual",
            "Significant_After_Holm_full"
        ],
        [
            "Outcome", "Predictor", "Residual-DF Holm p",
            "Full-DF Holm p", "Residual-DF decision",
            "Full-DF decision"
        ],
        {
            "p_adjusted_Holm_residual": fmt_p,
            "p_adjusted_Holm_full": fmt_p,
        }
    )

    doc.add_heading("15.2 Sensitivity findings", level=2)

    doc.add_paragraph(
        "Some nominal sensitivity-test conclusions differed between "
        "the two degrees-of-freedom approaches. In particular, the "
        "age-group tests for FPG_Higher in the n=2,292 and n=2,255 "
        "sensitivity models were just above 0.05 under residual DF "
        "and just below 0.05 under full design DF. These nominal "
        "sensitivity findings should not be interpreted as replacing "
        "the primary Holm-adjusted results."
    )

    doc.add_heading("16. Integrated interpretation", level=1)

    doc.add_paragraph(
        "The primary regression analysis identified associations between "
        "sex and overall classification disagreement, sex and FPG_Higher, "
        "and age group and A1C_Higher after Holm correction across the "
        "eight primary predictor-level tests. The degrees-of-freedom "
        "sensitivity comparison did not change these three primary "
        "adjusted decisions."
    )

    doc.add_paragraph(
        "The pairwise age comparisons for A1C_Higher showed that the "
        "20–39 group differed from both the 40–59 and 60+ groups after "
        "Holm correction, whereas the 40–59 versus 60+ comparison did "
        "not remain significant."
    )

    doc.add_paragraph(
        "The BMI coefficient estimates are conditional associations "
        "within the BMI-adjusted models. The BMI omnibus tests did not "
        "remain statistically significant after Holm correction across "
        "the eight primary regression tests. Individual coefficient "
        "p-values are nominal and should not be treated as multiplicity-"
        "adjusted confirmatory findings."
    )

    doc.add_paragraph(
        "All findings are associations within a cross-sectional survey "
        "analysis. They do not establish causation or determine which "
        "laboratory test is clinically correct for an individual."
    )

    doc.add_heading("17. Additional source files used for this update", level=1)

    for key, path in FILES.items():
        add_bullet(doc, f"{key}: {path.relative_to(ROOT)}")

    doc.add_paragraph(
        "This update appends the Step 15 and Step 16 analyses to the "
        "existing statistical report. The original report is not "
        "overwritten. All numerical tables in the added sections are "
        "populated from the named CSV source files."
    )

    doc.save(OUTPUT_REPORT)

    # Reopen the generated file to confirm it is readable.
    check = Document(OUTPUT_REPORT)

    print("REPORT UPDATE COMPLETED")
    print("Original report preserved:", SOURCE_REPORT)
    print("Revised report:", OUTPUT_REPORT)
    print("Revised report size:", OUTPUT_REPORT.stat().st_size, "bytes")
    print("Paragraphs:", len(check.paragraphs))
    print("Tables:", len(check.tables))
    print("Step 15 contrasts:", len(step15))
    print("Step 16 primary tests:", len(full_primary))
    print("Step 16 sensitivity tests:", len(full_sensitivity))
    print("Full-design validation records:", len(full_validation))
    print("Residual-DF validation records:", len(residual_validation))

if __name__ == "__main__":
    main()
