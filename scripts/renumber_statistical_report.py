from pathlib import Path
from docx import Document

src = Path("reports/nhanes_statistical_analysis_report_consolidated.docx")
dst = Path("reports/nhanes_statistical_analysis_report_final.docx")
if not src.exists():
    raise FileNotFoundError(f"Run from project root; missing {src}")

doc = Document(src)
mapping = {
    "13. Pairwise age comparisons": "11. Pairwise age comparisons",
    "14. Multivariable survey-weighted logistic regression": "12. Multivariable survey-weighted logistic regression",
    "14.1 Full survey design degrees of freedom": "12.1 Full survey design degrees of freedom",
    "14.2 Residual degrees of freedom": "12.2 Residual degrees of freedom",
    "14.3 Model validation": "12.3 Model validation",
    "15. Degrees-of-freedom comparison": "13. Degrees-of-freedom comparison",
    "15.1 Primary Holm-adjusted findings": "13.1 Primary Holm-adjusted findings",
    "15.2 Sensitivity findings": "13.2 Sensitivity findings",
    "16. Integrated interpretation": "14. Integrated interpretation",
    "17. Additional source files used for this update": "15. Additional source files used for this update",
    "18. Integrated conclusion": "16. Integrated conclusion",
    "19. Project file inventory": "17. Project file inventory",
}
seen = set()
for p in doc.paragraphs:
    old = p.text.strip()
    if old in mapping:
        p.text = mapping[old]
        seen.add(old)

missing = set(mapping) - seen
if missing:
    raise RuntimeError("Missing expected headings; no output saved: " + "; ".join(sorted(missing)))

doc.save(dst)
check = Document(dst)
heads = [p.text.strip() for p in check.paragraphs if p.style.name.startswith("Heading")]
expected = [
    "Executive summary",
    "1. Research objective and scope",
    "2. Data sources and variables",
    "3. Cohort construction and sample flow",
    "4. Laboratory classification rules",
    "5. Descriptive classification results",
    "6. Survey design and weighted estimates",
    "7. Subgroup analyses",
    "8. Interpretation of subgroup findings",
    "9. Data quality and reproducibility audits",
    "10. Limitations and qualifications",
    "11. Pairwise age comparisons",
    "12. Multivariable survey-weighted logistic regression",
    "12.1 Full survey design degrees of freedom",
    "12.2 Residual degrees of freedom",
    "12.3 Model validation",
    "13. Degrees-of-freedom comparison",
    "13.1 Primary Holm-adjusted findings",
    "13.2 Sensitivity findings",
    "14. Integrated interpretation",
    "15. Additional source files used for this update",
    "16. Integrated conclusion",
    "17. Project file inventory",
]
if any(h not in heads for h in expected):
    raise RuntimeError("Post-save heading verification failed.")
if [heads.index(h) for h in expected] != sorted(heads.index(h) for h in expected):
    raise RuntimeError("Post-save heading order verification failed.")

print("FINAL REPORT STRUCTURE CORRECTION: PASS")
print(f"Source preserved: {src.resolve()}")
print(f"Final report: {dst.resolve()}")
print(f"Renumbered headings: {len(seen)}")
print(f"Tables preserved: {len(check.tables)}")
print(f"File size: {dst.stat().st_size} bytes")
print("\nFINAL HEADING ORDER")
for h in heads:
    print(h)
