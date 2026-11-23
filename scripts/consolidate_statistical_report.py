from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "reports" / "nhanes_statistical_analysis_report_revised.docx"
OUTPUT = ROOT / "reports" / "nhanes_statistical_analysis_report_consolidated.docx"

OLD_SUBTITLE = "NHANES 2021–2023 cycle files (J suffix) | Analysis documentation"
CORRECT_SUBTITLE = "NHANES 2017–2018 cycle files (J suffix) | Analysis documentation"

if not SOURCE.exists():
    raise FileNotFoundError(f"Revised source report not found: {SOURCE}")

doc = Document(SOURCE)


# ---------- Helpers ----------
def paragraph_text(el):
    if el.tag.endswith("}p"):
        return Paragraph(el, doc).text.strip()
    return ""


def find_heading(text):
    for el in list(doc._body._element):
        if paragraph_text(el) == text:
            return el
    raise ValueError(f"Could not find report heading: {text}")


def remove_block_between(start_text, end_text, keep_start=True):
    body = doc._body._element
    children = list(body)
    start = next(
        (i for i, el in enumerate(children) if paragraph_text(el) == start_text),
        None,
    )
    end = next(
        (i for i, el in enumerate(children) if paragraph_text(el) == end_text),
        None,
    )

    if start is None or end is None or end <= start:
        raise ValueError(
            f"Could not locate block {start_text!r} to {end_text!r}"
        )

    first = start if keep_start else start + 1

    for el in children[first:end]:
        body.remove(el)


def set_table_rows(table, rows):
    # Rebuild the table while retaining its existing style and first-row formatting.
    while len(table.rows) > 1:
        table._tbl.remove(table.rows[-1]._tr)

    for row_data in rows[1:]:
        cells = table.add_row().cells

        for i, value in enumerate(row_data):
            cells[i].text = str(value)

    for i, value in enumerate(rows[0]):
        table.rows[0].cells[i].text = str(value)


def set_cell_shading(cell, fill="D9EAF7"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(
        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}fill",
        fill,
    )
    tcPr.append(shd)


def style_table(table):
    table.style = "Table Grid"

    for cell in table.rows[0].cells:
        set_cell_shading(cell)

        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True


def add_heading(text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.add_run(text)
    return p


def add_para(text):
    return doc.add_paragraph(text)


# ---------- Correct NHANES cycle subtitle ----------
subtitle_matches = [
    p for p in doc.paragraphs
    if p.text.strip() in {OLD_SUBTITLE, CORRECT_SUBTITLE}
]

if len(subtitle_matches) != 1:
    raise ValueError(
        "Expected exactly one NHANES cycle subtitle in the "
        f"revised report; found {len(subtitle_matches)}."
    )

subtitle_matches[0].text = CORRECT_SUBTITLE


# ---------- Update executive summary ----------
paras = doc.paragraphs

summary_heading = next(
    (p for p in paras if p.text.strip() == "Executive summary"),
    None,
)

section1 = next(
    (p for p in paras if p.text.strip() == "1. Research objective and scope"),
    None,
)

if summary_heading is None or section1 is None:
    raise ValueError(
        "Executive summary or Section 1 heading not found."
    )

# Replace all paragraphs between Executive summary and Section 1
# with one complete summary.
body = doc._body._element
children = list(body)

si = next(
    i for i, el in enumerate(children)
    if paragraph_text(el) == "Executive summary"
)

s1i = next(
    i for i, el in enumerate(children)
    if paragraph_text(el) == "1. Research objective and scope"
)

for el in children[si + 1:s1i]:
    body.remove(el)

summary = (
    "This report documents the reconstructed NHANES 2017–2018 (J-cycle) "
    "statistical analysis comparing adult diabetes-category classification "
    "based on glycated haemoglobin (HbA1c) and fasting plasma glucose (FPG). "
    "The final analytical sample contains 2,292 adults with positive fasting "
    "subsample weights and both laboratory measurements. Survey-weighted "
    "classification agreement was 58.33% (SE 1.94%; 95% CI 54.53%–62.13%). "
    "The weighted proportion classified in a higher category by FPG was "
    "35.34%, compared with 6.33% in the higher-HbA1c direction. Subgroup "
    "analyses identified Holm-adjusted associations of sex with overall "
    "disagreement and FPG_Higher, and age group with A1C_Higher. Pairwise age "
    "comparisons showed that the 20–39 group differed from both older groups "
    "for A1C_Higher after Holm adjustment. In multivariable survey-weighted "
    "logistic regression, three predictor-level associations remained "
    "significant after Holm correction across eight primary tests: sex with "
    "Disagreement, sex with FPG_Higher, and age group with A1C_Higher. These "
    "same three decisions were obtained using both full-survey-design and "
    "residual degrees-of-freedom inference. The full-design-DF approach is "
    "designated as the primary inferential convention; residual-DF results "
    "are retained as a sensitivity comparison. All findings are cross-sectional "
    "associations and do not establish causation or determine which laboratory "
    "test is clinically correct for an individual."
)

insert_before = section1._p
new_p = OxmlElement("w:p")
insert_before.addprevious(new_p)
Paragraph(new_p, doc).add_run(summary)


# ---------- Correct the cohort flow table ----------
if len(doc.tables) < 1:
    raise ValueError("The report does not contain the expected cohort table.")

cohort_table = doc.tables[0]

cohort_rows = [
    ["Cohort stage", "Participants (n)"],
    ["Original GLU_J fasting-laboratory source cohort", "3,036"],
    ["Reconstructed fasting design base (positive WTSAF2YR)", "2,711"],
    ["Adults aged 20 years or older in the design base", "2,295"],
    ["Adults with both HbA1c and FPG results", "2,292"],
    ["Final adult analytical sample (both tests; positive fasting weight)", "2,292"],
]

if len(cohort_table.columns) != 2:
    raise ValueError(
        "Unexpected cohort table structure; expected two columns."
    )

set_table_rows(cohort_table, cohort_rows)
style_table(cohort_table)


# Add a note after the first table clarifying the source-level distinction.
table_el = cohort_table._tbl
note_el = OxmlElement("w:p")
table_el.addnext(note_el)

note_p = Paragraph(note_el, doc)
note_run = note_p.add_run(
    "Cohort note: the original GLU_J source-cohort availability counts are "
    "separate source-level checks and are not sequential stages in this "
    "reconstructed design-base flow. Within the 2,711-person design base, "
    "four HbA1c results were missing (one participant under age 20 and three "
    "adults); fasting glucose was present for all 2,711 records."
)
note_run.italic = True


# ---------- Replace the old conclusion with a current final conclusion ----------
body_children = list(body)

sec11_i = next(
    (i for i, el in enumerate(body_children)
     if paragraph_text(el) == "11. Conclusion"),
    None,
)

sec12_i = next(
    (i for i, el in enumerate(body_children)
     if paragraph_text(el) == "12. Project file inventory"),
    None,
)

sec13_i = next(
    (i for i, el in enumerate(body_children)
     if paragraph_text(el) == "13. Pairwise age comparisons"),
    None,
)

if None in (sec11_i, sec12_i, sec13_i) or not (
    sec11_i < sec12_i < sec13_i
):
    raise ValueError(
        "Could not safely identify the original conclusion, inventory "
        "and appended sections."
    )

# Remove old Section 11 and Section 12 blocks, including their contents,
# but keep later sections.
children = list(body)

sec11_i = next(
    i for i, el in enumerate(children)
    if paragraph_text(el) == "11. Conclusion"
)

sec13_i = next(
    i for i, el in enumerate(children)
    if paragraph_text(el) == "13. Pairwise age comparisons"
)

for el in children[sec11_i:sec13_i]:
    body.remove(el)


# Remove obsolete end markers and update notes left over from the append-only version.
for el in list(body):
    t = paragraph_text(el)

    if (
        t == "End of report"
        or t.startswith(
            "This update appends the Step 15 and Step 16 analyses"
        )
    ):
        body.remove(el)


# Append a newly ordered conclusion and inventory after all Step 15/16 content.
add_heading("18. Integrated conclusion", 1)

add_para(
    "In the reconstructed adult fasting-laboratory sample (n=2,292), "
    "HbA1c and FPG classification agreement was 58.33% on a survey-weighted "
    "basis. Directional disagreement was more common toward a higher FPG "
    "category (35.34%) than toward a higher HbA1c category (6.33%)."
)

add_para(
    "After Holm correction across the nine subgroup tests, sex was associated "
    "with overall classification disagreement and FPG_Higher, while age group "
    "was associated with A1C_Higher. Pairwise age comparisons for A1C_Higher "
    "indicated differences between ages 20–39 and 40–59 and between ages "
    "20–39 and 60+, but not between the two older groups."
)

add_para(
    "In the primary multivariable survey-weighted logistic regression analysis, "
    "three of eight predictor-level omnibus tests remained significant after "
    "Holm correction: sex with Disagreement, sex with FPG_Higher, and age group "
    "with A1C_Higher. The same three decisions were obtained under full-design-DF "
    "and residual-DF inference. Full survey design DF (15) is used as the primary "
    "inferential convention, with residual-DF results reported as sensitivity "
    "analyses."
)

add_para(
    "BMI omnibus tests did not remain significant after Holm correction. "
    "Individual BMI coefficient p-values are nominal and should not be "
    "interpreted as multiplicity-adjusted confirmatory evidence. Sensitivity "
    "analyses also showed that some age-group tests for FPG_Higher were close "
    "to the 0.05 threshold and changed nominal significance depending on the "
    "degrees-of-freedom convention."
)

add_para(
    "The analysis is cross-sectional. The observed associations do not "
    "establish causation, and the comparison does not establish which "
    "laboratory test is clinically correct for any participant. Predictive "
    "model development is a separate subsequent phase and is not part of "
    "the statistical results documented here."
)

add_heading("19. Project file inventory", 1)

add_para(
    "The reconstructed project stores its main artifacts in the following locations:"
)

for item in [
    "data/raw/ — six original NHANES XPT source files;",
    "data/processed/nhanes_reconstructed_fasting_design_base.csv — 2,711-record fasting design base;",
    "data/processed/nhanes_reconstructed_adult_complete_lab.csv — final 2,292-participant analytical dataset;",
    "scripts/ — Python data-audit/export scripts and R survey-analysis scripts;",
    "results/ — survey agreement, subgroup estimates, pairwise comparisons, regression estimates and significance tests;",
    "audits/raw_data_sha256.txt — SHA-256 manifest for the six source files;",
    "audits/seqn_integrity_audit.csv — participant identifier integrity audit;",
    "reports/ — statistical analysis reports.",
]:
    add_para(item)

add_para("End of consolidated report")


# ---------- General formatting ----------
for section in doc.sections:
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)

for p in doc.paragraphs:
    if p.style and p.style.name == "Normal":
        for run in p.runs:
            run.font.name = "Calibri"
            run.font.size = Pt(10)


OUTPUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUTPUT)


# ---------- Reopen and perform structural checks ----------
check = Document(OUTPUT)

texts = [
    p.text.strip()
    for p in check.paragraphs
    if p.text.strip()
]

required = [
    "Executive summary",
    "1. Research objective and scope",
    "13. Pairwise age comparisons",
    "14. Multivariable survey-weighted logistic regression",
    "15. Degrees-of-freedom comparison",
    "16. Integrated interpretation",
    "18. Integrated conclusion",
    "19. Project file inventory",
    "End of consolidated report",
]

missing = [x for x in required if x not in texts]

if missing:
    raise RuntimeError(
        f"Consolidated report failed heading checks: {missing}"
    )

if len(check.tables) != 15:
    raise RuntimeError(
        f"Expected 15 tables after consolidation; found {len(check.tables)}"
    )

if len(check.tables[0].rows) != 6:
    raise RuntimeError(
        "Cohort table does not contain the six expected rows."
    )

# Verify the corrected cycle description in the generated document.
all_text = "\n".join(texts)

if OLD_SUBTITLE in all_text or "NHANES 2021–2023" in all_text:
    raise RuntimeError(
        "Incorrect NHANES cycle reference remains in the consolidated report."
    )

if CORRECT_SUBTITLE not in all_text:
    raise RuntimeError(
        "Corrected NHANES cycle subtitle was not found in the consolidated report."
    )

if "NHANES 2017–2018 (J-cycle)" not in all_text:
    raise RuntimeError(
        "Corrected NHANES cycle description was not found in the executive summary."
    )


print("CONSOLIDATION COMPLETED")
print(f"Source report preserved: {SOURCE}")
print(f"Consolidated report: {OUTPUT}")
print(f"File size: {OUTPUT.stat().st_size} bytes")
print(f"Paragraphs: {len(check.paragraphs)}")
print(f"Tables: {len(check.tables)}")
print("Cohort flow: 3036 -> 2711 -> 2295 adults -> 2292 complete adult cases")
print("Executive summary updated: YES")
print("NHANES cycle subtitle corrected: YES")
print("Conclusion and inventory moved to end: YES")
print("Cycle-reference validation: PASS")