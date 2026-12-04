"""The README's PDF table must describe the refusal rule the code applies (P1-02 F1)."""

from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"


def test_readme_pdf_table_names_garbled_pages_and_the_combined_rule():
    readme = README.read_text(encoding="utf-8")
    table = readme.split("## PDFs", 1)[1].split("\n## ", 1)[0]
    rows = [r for r in table.splitlines() if r.startswith("|")]
    # ASOH's rule (G-001): scanned and garbled pages share one limit of half the pages.
    refused = next(r for r in rows if "More than half" in r)
    assert "garbled" in refused and "added together" in refused
    assert "Half or fewer of its pages are scanned images" not in table
