
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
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
    "residual_validation": RESULTS_DIR / "reconstructed_step16_model_validation.csv",
    "full_or": (
        RESULTS_DIR
        / "step16_full_design_df_native"
        / "step16_full_design_df_adjusted_odds_ratios.csv"
    ),
    "full_primary": (
        RESULTS_DIR
        / "step16_full_design_df_native"
        / "step16_full_design_df_primary_significance.csv"
    ),
    "full_sensitivity": (
        RESULTS_DIR
        / "step16_full_design_df_native"
        / "step16_full_design_df_sensitivity_significance.csv"
    ),
    "full_validation": (
        RESULTS_DIR
        / "step16_full_design_df_native"
        / "step16_full_design_df_model_validation.csv"
    ),
}

PRIMARY_MODELS = {
    "Disagreement_Primary": {
        "sample_size": 2255,
        "residual_df": 9,
        "coefficients": 7,
    },
    "FPG_Higher_Primary": {
        "sample_size": 2255,
        "residual_df": 9,
        "coefficients": 7,
    },
    "A1C_Higher_Primary": {
        "sample_size": 2292,
        "residual_df": 12,
        "coefficients": 4,
    },
}

EXPECTED_HOLM_ASSOCIATIONS = {
    ("Disagreement", "Sex"),
    ("FPG_Higher", "Sex"),
    ("A1C_Higher", "Age_Group"),
}

# Expected directions of sensitivity-model adjusted odds ratios.
# These checks apply to both inference approaches.
EXPECTED_SENSITIVITY_DIRECTIONS = {
    ("Disagreement_Sensitivity", "SexMale"): "greater",
    ("Disagreement_CompleteCase_NoBMI_Sensitivity", "SexMale"): "greater",
    ("FPG_Higher_Sensitivity", "SexMale"): "greater",
    ("FPG_Higher_CompleteCase_NoBMI_Sensitivity", "SexMale"): "greater",
    ("A1C_Higher_Sensitivity", "SexMale"): "less",
    ("A1C_Higher_Sensitivity", "Age_Group40-59"): "greater",
    ("A1C_Higher_Sensitivity", "Age_Group60+"): "greater",
}


def require_files():
    missing = [
        str(path)
        for path in [SOURCE_REPORT, *FILES.values()]
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Required report or analysis files are missing:\n"
            + "\n".join(missing)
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

    if value < 0.0001:
        return "<0.0001"

    return f"{value:.4f}"


def bool_value(value):
    if isinstance(value, bool):
        return value

    if pd.isna(value):
        return False

    return str(value).strip().lower() in {"true", "1", "yes"}


def bool_series(series):
    return series.map(bool_value)


def add_table(doc, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.text = str(header)

        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.bold = True
                run.font.size = Pt(8)

    for row in rows:
        cells = table.add_row().cells

        for index, value in enumerate(row):
            cells[index].text = str(value)
            cells[index].vertical_alignment = (
                WD_CELL_VERTICAL_ALIGNMENT.CENTER
            )

            for paragraph in cells[index].paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(8)

    if widths:
        for row in table.rows:
            for index, width in enumerate(widths):
                row.cells[index].width = Inches(width)

    doc.add_paragraph()
    return table


def add_dataframe_table(
    doc,
    dataframe,
    columns,
    headers=None,
    formatters=None,
):
    headers = headers or columns
    formatters = formatters or {}

    rows = []

    for _, record in dataframe.iterrows():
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


def add_primary_coefficient_table(doc, dataframe):
    columns = [
        "Model_ID",
        "Term",
        "Sample_Size",
        "Model_DF",
        "Odds_Ratio",
        "CI_Lower",
        "CI_Upper",
        "p_value",
    ]

    add_dataframe_table(
        doc,
        dataframe,
        columns,
        [
            "Model",
            "Predictor",
            "n",
            "DF",
            "Adjusted OR",
            "95% CI lower",
            "95% CI upper",
            "Nominal p-value",
        ],
        {
            "Odds_Ratio": lambda x: fmt(x, 3),
            "CI_Lower": lambda x: fmt(x, 3),
            "CI_Upper": lambda x: fmt(x, 3),
            "p_value": fmt_p,
        },
    )


def add_omnibus_table(doc, dataframe, include_holm):
    columns = [
        "Outcome",
        "Predictor",
        "Sample_Size",
        "F_statistic",
        "Numerator_df",
        "Denominator_df",
        "p_value",
    ]

    headers = [
        "Outcome",
        "Predictor",
        "n",
        "F",
        "Numerator DF",
        "Denominator DF",
        "Raw p-value",
    ]

    if include_holm:
        columns.extend([
            "p_adjusted_Holm",
            "Significant_After_Holm",
        ])
        headers.extend([
            "Holm-adjusted p",
            "Significant after Holm",
        ])

    formatters = {
        "F_statistic": lambda x: fmt(x, 3),
        "p_value": fmt_p,
    }

    if include_holm:
        formatters["p_adjusted_Holm"] = fmt_p

    add_dataframe_table(
        doc,
        dataframe,
        columns,
        headers,
        formatters,
    )


def validate_sensitivity_directions(dataframe, approach_name):
    required_columns = {
        "Model_ID",
        "Term",
        "Odds_Ratio",
    }

    missing_columns = required_columns.difference(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"{approach_name} coefficient output is missing columns: "
            f"{sorted(missing_columns)}"
        )

    for (model_id, term), expected_direction in (
        EXPECTED_SENSITIVITY_DIRECTIONS.items()
    ):
        records = dataframe[
            (dataframe["Model_ID"] == model_id)
            & (dataframe["Term"] == term)
        ]

        if len(records) != 1:
            raise ValueError(
                f"{approach_name} output must contain exactly one "
                f"coefficient for {model_id} / {term}; "
                f"found {len(records)}."
            )

        odds_ratio = float(records.iloc[0]["Odds_Ratio"])

        if not pd.notna(odds_ratio) or odds_ratio <= 0:
            raise ValueError(
                f"{approach_name} has an invalid odds ratio for "
                f"{model_id} / {term}."
            )

        if expected_direction == "greater" and not odds_ratio > 1:
            raise ValueError(
                f"{approach_name} sensitivity direction check failed: "
                f"{model_id} / {term} was expected to have OR > 1, "
                f"but the observed OR was {odds_ratio}."
            )

        if expected_direction == "less" and not odds_ratio < 1:
            raise ValueError(
                f"{approach_name} sensitivity direction check failed: "
                f"{model_id} / {term} was expected to have OR < 1, "
                f"but the observed OR was {odds_ratio}."
            )


def validate_inputs(data):
    step15 = data["step15"]
    residual_or = data["residual_or"]
    residual_primary = data["residual_primary"]
    residual_sensitivity = data["residual_sensitivity"]
    residual_validation = data["residual_validation"]

    full_or = data["full_or"]
    full_primary = data["full_primary"]
    full_sensitivity = data["full_sensitivity"]
    full_validation = data["full_validation"]

    if len(step15) != 3:
        raise ValueError(
            "Step 15 must contain exactly three pairwise age contrasts."
        )

    if len(residual_validation) != 8 or len(full_validation) != 8:
        raise ValueError(
            "Expected eight model-validation records in each approach."
        )

    if len(residual_primary) != 8 or len(full_primary) != 8:
        raise ValueError(
            "Expected eight primary omnibus tests in each approach."
        )

    if len(residual_sensitivity) != 10 or len(full_sensitivity) != 10:
        raise ValueError(
            "Expected ten sensitivity omnibus tests in each approach."
        )

    if not step15["Degrees_of_Freedom"].eq(15).all():
        raise ValueError(
            "Pairwise age comparisons do not consistently use DF=15."
        )

    if not residual_validation["Survey_DF"].eq(15).all():
        raise ValueError(
            "Residual-DF validation does not consistently show Survey_DF=15."
        )

    if not residual_validation["Residual_DF"].isin([9, 12]).all():
        raise ValueError(
            "Unexpected residual degrees of freedom in validation output."
        )

    if not full_validation["Inference_DF"].eq(15).all():
        raise ValueError(
            "Full-design-DF validation does not consistently show DF=15."
        )

    if not residual_or["Model_DF"].isin([9, 12]).all():
        raise ValueError(
            "Unexpected residual-DF coefficient inference values."
        )

    if not full_or["Model_DF"].eq(15).all():
        raise ValueError(
            "Full-design-DF coefficient output does not consistently show DF=15."
        )

    for validation_name, validation in [
        ("residual-DF", residual_validation),
        ("full-design-DF", full_validation),
    ]:
        finite_estimates = bool_series(
            validation["All_Estimates_Finite"]
        )
        finite_errors = bool_series(
            validation["All_SEs_Finite"]
        )

        if not finite_estimates.all():
            raise ValueError(
                f"{validation_name} validation contains non-finite estimates."
            )

        if not finite_errors.all():
            raise ValueError(
                f"{validation_name} validation contains non-finite standard errors."
            )

    for model_id, expected in PRIMARY_MODELS.items():
        records = residual_validation[
            residual_validation["Model_ID"] == model_id
        ]

        if len(records) != 1:
            raise ValueError(
                f"Expected exactly one residual validation record for {model_id}."
            )

        record = records.iloc[0]

        if int(record["Sample_Size"]) != expected["sample_size"]:
            raise ValueError(
                f"Unexpected sample size for {model_id}."
            )

        if int(record["Residual_DF"]) != expected["residual_df"]:
            raise ValueError(
                f"Unexpected residual DF for {model_id}."
            )

        if int(record["Number_of_Coefficients"]) != expected["coefficients"]:
            raise ValueError(
                f"Unexpected coefficient count for {model_id}."
            )

    if (
        "p_adjusted_Holm" not in residual_primary.columns
        or "Significant_After_Holm" not in residual_primary.columns
    ):
        raise ValueError(
            "Residual primary omnibus results lack Holm-adjustment fields."
        )

    significant_rows = residual_primary[
        bool_series(residual_primary["Significant_After_Holm"])
    ]

    observed_associations = set(
        zip(
            significant_rows["Outcome"],
            significant_rows["Predictor"],
        )
    )

    if observed_associations != EXPECTED_HOLM_ASSOCIATIONS:
        raise ValueError(
            "The residual-DF primary Holm-significant associations do not "
            "match the expected three associations. "
            f"Observed: {observed_associations}"
        )

    if (
        "p_adjusted_Holm" in residual_sensitivity.columns
        or "Significant_After_Holm" in residual_sensitivity.columns
    ):
        raise ValueError(
            "Sensitivity omnibus results unexpectedly contain Holm fields. "
            "Do not present unadjusted sensitivity tests as Holm-adjusted."
        )

    if (
        "p_adjusted_Holm" not in full_primary.columns
        or "Significant_After_Holm" not in full_primary.columns
    ):
        raise ValueError(
            "Full-design primary omnibus results lack Holm-adjustment fields."
        )

    # Confirm that the sensitivity coefficient directions used in
    # Section 16.4 are supported by both reconstructed coefficient files.
    validate_sensitivity_directions(
        residual_or,
        "Residual-DF",
    )

    validate_sensitivity_directions(
        full_or,
        "Full-design-DF",
    )

    return True


def add_validation_table(doc, residual_validation, full_validation):
    # The parent section heading is added in main().
    # This function adds the explanatory text and validation table only.

    doc.add_paragraph(
        "The validation outputs were checked for model sample size, "
        "survey degrees of freedom, inference degrees of freedom, "
        "coefficient counts, and finite estimates and standard errors."
    )

    residual = residual_validation.copy()
    residual["Inference_DF"] = residual["Residual_DF"]
    residual["Approach"] = "Residual DF"

    full = full_validation.copy()
    full["Approach"] = "Full design DF"

    combined = pd.concat(
        [residual, full],
        ignore_index=True,
        sort=False,
    )

    add_dataframe_table(
        doc,
        combined,
        [
            "Approach",
            "Model_ID",
            "Sample_Size",
            "Survey_DF",
            "Inference_DF",
            "Number_of_Coefficients",
            "All_Estimates_Finite",
            "All_SEs_Finite",
        ],
        [
            "Approach",
            "Model",
            "n",
            "Survey DF",
            "Inference DF",
            "Coefficients",
            "Finite estimates",
            "Finite SEs",
        ],
    )


def add_primary_df_comparison(doc, residual_primary, full_primary):
    # The descriptive subsection heading is added in main().

    comparison = residual_primary.merge(
        full_primary,
        on=["Model_ID", "Outcome", "Predictor", "Sample_Size"],
        how="inner",
        suffixes=("_Residual", "_Full"),
    )

    if len(comparison) != 8:
        raise ValueError(
            "Could not match all eight primary omnibus tests "
            "between the two inference approaches."
        )

    comparison["Residual_p"] = comparison["p_value_Residual"]
    comparison["Full_design_p"] = comparison["p_value_Full"]
    comparison["Residual_DF"] = comparison["Denominator_df_Residual"]
    comparison["Full_design_DF"] = comparison["Denominator_df_Full"]
    comparison["Residual_Holm_p"] = comparison["p_adjusted_Holm_Residual"]
    comparison["Full_design_Holm_p"] = comparison["p_adjusted_Holm_Full"]

    add_dataframe_table(
        doc,
        comparison,
        [
            "Outcome",
            "Predictor",
            "Residual_DF",
            "Full_design_DF",
            "Residual_p",
            "Full_design_p",
            "Residual_Holm_p",
            "Full_design_Holm_p",
        ],
        [
            "Outcome",
            "Predictor",
            "Residual DF",
            "Full-design DF",
            "Residual raw p",
            "Full-design raw p",
            "Residual Holm p",
            "Full-design Holm p",
        ],
        {
            "Residual_p": fmt_p,
            "Full_design_p": fmt_p,
            "Residual_Holm_p": fmt_p,
            "Full_design_Holm_p": fmt_p,
        },
    )


def add_sensitivity_comparison(doc, residual_sensitivity, full_sensitivity):
    # The descriptive subsection heading is added in main().

    comparison = residual_sensitivity.merge(
        full_sensitivity,
        on=["Model_ID", "Outcome", "Predictor", "Sample_Size"],
        how="inner",
        suffixes=("_Residual", "_Full"),
    )

    if len(comparison) != 10:
        raise ValueError(
            "Could not match all ten sensitivity omnibus tests "
            "between the two inference approaches."
        )

    comparison["Residual_DF"] = comparison["Denominator_df_Residual"]
    comparison["Full_design_DF"] = comparison["Denominator_df_Full"]
    comparison["Residual_p"] = comparison["p_value_Residual"]
    comparison["Full_design_p"] = comparison["p_value_Full"]

    add_dataframe_table(
        doc,
        comparison,
        [
            "Outcome",
            "Predictor",
            "Residual_DF",
            "Full_design_DF",
            "Residual_p",
            "Full_design_p",
        ],
        [
            "Outcome",
            "Predictor",
            "Residual DF",
            "Full-design DF",
            "Residual raw p",
            "Full-design raw p",
        ],
        {
            "Residual_p": fmt_p,
            "Full_design_p": fmt_p,
        },
    )

    doc.add_paragraph(
        "These sensitivity omnibus p-values are presented without "
        "Holm adjustment. They should not be interpreted as multiplicity-"
        "adjusted findings."
    )


def main():
    require_files()

    data = {
        key: read_csv(key)
        for key in FILES
    }

    validate_inputs(data)

    step15 = data["step15"]
    residual_or = data["residual_or"]
    residual_primary = data["residual_primary"]
    residual_sensitivity = data["residual_sensitivity"]
    residual_validation = data["residual_validation"]

    full_or = data["full_or"]
    full_primary = data["full_primary"]
    full_sensitivity = data["full_sensitivity"]
    full_validation = data["full_validation"]

    doc = Document(SOURCE_REPORT)

    doc.add_page_break()

    # ---------------------------------------------------------
    # Section 13: Pairwise age comparisons
    # ---------------------------------------------------------

    doc.add_heading("13. Pairwise age comparisons", level=1)

    doc.add_paragraph(
        "Pairwise age-group comparisons were conducted for the "
        "A1C_Higher outcome following the age-group omnibus analysis. "
        "The three contrasts were evaluated using 15 degrees of freedom, "
        "with Holm adjustment across the three comparisons."
    )

    add_dataframe_table(
        doc,
        step15,
        [
            "Contrast",
            "Degrees_of_Freedom",
            "Odds_Ratio",
            "OR_CI_Lower",
            "OR_CI_Upper",
            "P_value",
            "Holm_Adjusted_P_value",
            "Holm_Significant",
        ],
        [
            "Age contrast",
            "DF",
            "OR",
            "95% CI lower",
            "95% CI upper",
            "Raw p",
            "Holm p",
            "Holm significant",
        ],
        {
            "Odds_Ratio": lambda x: fmt(x, 3),
            "OR_CI_Lower": lambda x: fmt(x, 3),
            "OR_CI_Upper": lambda x: fmt(x, 3),
            "P_value": fmt_p,
            "Holm_Adjusted_P_value": fmt_p,
        },
    )

    # ---------------------------------------------------------
    # Section 14: Primary residual-DF analysis
    # ---------------------------------------------------------

    doc.add_heading(
        "14. Multivariable regression: primary residual-DF analysis",
        level=1,
    )

    doc.add_paragraph(
        "The residual-degrees-of-freedom approach is treated as the "
        "primary inferential specification in this report. Coefficient-"
        "level confidence intervals and p-values use the model residual "
        "degrees of freedom recorded in the reconstructed model output. "
        "Omnibus predictor tests use the denominator degrees of freedom "
        "recorded in the corresponding primary significance output."
    )

    primary_coefficients = residual_or[
        residual_or["Model_ID"].isin(PRIMARY_MODELS.keys())
    ].copy()

    if primary_coefficients.empty:
        raise ValueError(
            "No primary coefficient records were found in the residual-DF file."
        )

    if set(primary_coefficients["Model_ID"].unique()) != set(PRIMARY_MODELS):
        raise ValueError(
            "The residual-DF coefficient file does not contain all three "
            "expected primary models."
        )

    doc.add_heading("14.1 Adjusted odds ratios", level=2)

    doc.add_paragraph(
        "The table reports adjusted odds ratios, confidence intervals, "
        "and nominal coefficient-level p-values. These coefficient-level "
        "p-values are not Holm-adjusted."
    )

    add_primary_coefficient_table(
        doc,
        primary_coefficients,
    )

    doc.add_heading("14.2 Primary omnibus tests", level=2)

    doc.add_paragraph(
        "Holm adjustment was applied across the eight primary omnibus "
        "predictor tests. Statistical significance is interpreted using "
        "the adjusted p-values."
    )

    add_omnibus_table(
        doc,
        residual_primary,
        include_holm=True,
    )

    doc.add_heading("14.3 Sensitivity omnibus tests", level=2)

    doc.add_paragraph(
        "Sensitivity analyses assess the stability of the findings under "
        "alternative cohort specifications. Their p-values are reported "
        "as supplied by the reconstructed sensitivity output and are not "
        "presented as Holm-adjusted."
    )

    add_omnibus_table(
        doc,
        residual_sensitivity,
        include_holm=False,
    )

    doc.add_heading("14.4 Primary model validation", level=2)

    add_validation_table(
        doc,
        residual_validation,
        full_validation,
    )

    # ---------------------------------------------------------
    # Section 15: Supplementary full-design-DF analysis
    # ---------------------------------------------------------

    doc.add_heading(
        "15. Supplementary full-design-DF comparison",
        level=1,
    )

    doc.add_paragraph(
        "A supplementary inference specification uses 15 degrees of "
        "freedom, corresponding to the survey design degrees of freedom "
        "recorded in the validation output. This analysis is presented "
        "for comparison and does not replace the residual-DF primary "
        "analysis."
    )

    full_primary_coefficients = full_or[
        full_or["Model_ID"].isin(PRIMARY_MODELS.keys())
    ].copy()

    doc.add_heading(
        "15.1 Full-design-DF adjusted odds ratios",
        level=2,
    )

    add_primary_coefficient_table(
        doc,
        full_primary_coefficients,
    )

    doc.add_heading(
        "15.2 Full-design-DF primary omnibus tests",
        level=2,
    )

    add_omnibus_table(
        doc,
        full_primary,
        include_holm=True,
    )

    doc.add_heading(
        "15.3 Full-design-DF sensitivity omnibus tests",
        level=2,
    )

    add_omnibus_table(
        doc,
        full_sensitivity,
        include_holm=False,
    )

    doc.add_heading(
        "15.4 Primary omnibus comparison between DF approaches",
        level=2,
    )

    add_primary_df_comparison(
        doc,
        residual_primary,
        full_primary,
    )

    doc.add_heading(
        "15.5 Sensitivity omnibus comparison between DF approaches",
        level=2,
    )

    add_sensitivity_comparison(
        doc,
        residual_sensitivity,
        full_sensitivity,
    )

    # ---------------------------------------------------------
    # Section 16: Integrated interpretation
    # ---------------------------------------------------------

    doc.add_heading(
        "16. Integrated interpretation of Step 15 and Step 16",
        level=1,
    )

    doc.add_heading(
        "16.1 Primary multiplicity-adjusted findings",
        level=2,
    )

    add_bullet(
        doc,
        "Sex was associated with classification disagreement after "
        "Holm adjustment in the primary residual-DF analysis."
    )

    add_bullet(
        doc,
        "Sex was associated with the FPG_Higher outcome after "
        "Holm adjustment in the primary residual-DF analysis."
    )

    add_bullet(
        doc,
        "Age group was associated with the A1C_Higher outcome after "
        "Holm adjustment in the primary residual-DF analysis."
    )

    doc.add_paragraph(
        "These are the three predictor-level associations that remained "
        "significant after Holm correction across the eight primary "
        "omnibus tests. The interpretation is based on the omnibus "
        "multiplicity-adjusted results, not on unadjusted coefficient "
        "p-values."
    )

    doc.add_heading(
        "16.2 Coefficient-level interpretation",
        level=2,
    )

    add_bullet(
        doc,
        "For classification disagreement, the adjusted odds ratio "
        "for males relative to females was approximately 1.63."
    )

    add_bullet(
        doc,
        "For FPG_Higher, the adjusted odds ratio for males relative "
        "to females was approximately 1.90."
    )

    add_bullet(
        doc,
        "For A1C_Higher, the adjusted odds ratio for males relative "
        "to females was approximately 0.62."
    )

    add_bullet(
        doc,
        "For A1C_Higher, the adjusted odds ratios were approximately "
        "2.28 for ages 40–59 and 3.58 for ages 60 and above, relative "
        "to the reference age group."
    )

    doc.add_paragraph(
        "These coefficient-level estimates describe adjusted associations. "
        "Their individual p-values are nominal and should not be confused "
        "with the Holm-adjusted omnibus conclusions."
    )

    doc.add_heading(
        "16.3 BMI findings",
        level=2,
    )

    doc.add_paragraph(
        "The BMI-category omnibus test for classification disagreement "
        "had a raw p-value of approximately 0.035, but its Holm-adjusted "
        "p-value was approximately 0.143. It therefore did not meet the "
        "0.05 threshold after correction across the primary omnibus tests. "
        "The BMI result should not be described as a multiplicity-adjusted "
        "significant finding."
    )

    doc.add_heading(
        "16.4 Sensitivity and denominator-DF considerations",
        level=2,
    )

    doc.add_paragraph(
        "The sensitivity coefficient estimates showed directionally "
        "consistent adjusted associations across the reported alternative "
        "cohort specifications and both denominator-DF approaches. The "
        "adjusted odds ratios for males were above 1 in the Disagreement "
        "and FPG_Higher sensitivity models, and below 1 in the "
        "A1C_Higher sensitivity model. For A1C_Higher, the adjusted odds "
        "ratios for both the 40–59 and 60-and-above age groups were above "
        "1 relative to the reference age group. These directional "
        "observations are based on the sensitivity coefficient estimates, "
        "not on the omnibus F-tests."
    )

    doc.add_paragraph(
        "The FPG_Higher age-group sensitivity omnibus results are close "
        "to the conventional 0.05 threshold and differ across the "
        "residual-DF and full-design-DF specifications. These results "
        "should therefore be treated cautiously and should not be "
        "presented as robust multiplicity-adjusted findings."
    )

    doc.add_paragraph(
        "The residual-DF approach remains the primary inferential "
        "specification in this report. The full-design-DF results are "
        "supplementary comparisons. Differences in denominator degrees "
        "of freedom can affect standard errors, confidence intervals, "
        "and p-values, particularly in models with limited residual "
        "degrees of freedom."
    )

    doc.add_heading(
        "16.5 Interpretation limitations",
        level=2,
    )

    add_bullet(
        doc,
        "The analyses are observational and cross-sectional; "
        "associations should not be interpreted as causal effects."
    )

    add_bullet(
        doc,
        "The primary complete-case models involving BMI use 2,255 "
        "participants, compared with 2,292 participants in the "
        "primary A1C_Higher model."
    )

    add_bullet(
        doc,
        "The small number of survey design degrees of freedom limits "
        "the precision of design-based inference."
    )

    add_bullet(
        doc,
        "Coefficient-level p-values and sensitivity p-values should "
        "not be represented as Holm-adjusted unless an adjusted "
        "value is explicitly supplied."
    )

    # ---------------------------------------------------------
    # Section 17: Supporting files and report generation
    # ---------------------------------------------------------

    doc.add_heading(
        "17. Supporting analysis files",
        level=1,
    )

    doc.add_paragraph(
        "The following reconstructed outputs were used to prepare "
        "the additional statistical reporting sections:"
    )

    for key, path in FILES.items():
        add_bullet(
            doc,
            f"{key}: {path.relative_to(ROOT)}"
        )

    doc.add_paragraph(
        "The original statistical analysis report was used as the "
        "source document. This script writes the revised report to "
        "a separate output file and does not overwrite the source report."
    )

    OUTPUT_REPORT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    doc.save(OUTPUT_REPORT)

    # Reopen the generated document to confirm that it is readable.
    verification = Document(OUTPUT_REPORT)

    if len(verification.paragraphs) == 0:
        raise RuntimeError(
            "The generated report contains no readable paragraphs."
        )

    if not OUTPUT_REPORT.is_file() or OUTPUT_REPORT.stat().st_size == 0:
        raise RuntimeError(
            "The revised report was not saved correctly."
        )

    print("Report generation completed.")
    print(f"Output: {OUTPUT_REPORT}")
    print(f"File size: {OUTPUT_REPORT.stat().st_size:,} bytes")
    print(f"Paragraphs: {len(verification.paragraphs)}")
    print(f"Tables: {len(verification.tables)}")


if __name__ == "__main__":
    main()
