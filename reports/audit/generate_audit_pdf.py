"""Generate PDF from the P4 prediction-time audit markdown."""

from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

MD_PATH = Path(__file__).resolve().parent / "prediction_time_audit_p4.md"
PDF_PATH = Path(__file__).resolve().parent / "prediction_time_audit_p4.pdf"

UNICODE_REPLACEMENTS = {
    "\u2014": "-",  # em dash
    "\u2013": "-",  # en dash
    "\u2192": "->",
    "\u2248": "~",
    "\u00b1": "+/-",
    "\u2194": "<->",
    "\u201c": '"',
    "\u201d": '"',
    "\u2018": "'",
    "\u2019": "'",
    "\u2514": "+",
    "\u251c": "+",
    "\u2502": "|",
    "\u2191": "^",
}


def sanitize(text: str) -> str:
    for src, dst in UNICODE_REPLACEMENTS.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


class AuditPDF(FPDF):
    """Simple PDF renderer for the audit markdown."""

    def safe_multi_cell(self, w: float, h: float, text: str) -> None:
        if not text.strip():
            return
        width = self.epw if w == 0 else w
        self.set_x(self.l_margin)
        # Break very long unbreakable tokens (paths, code) for narrow fonts.
        max_chunk = 90
        if len(text) > max_chunk and " " not in text[:max_chunk]:
            for i in range(0, len(text), max_chunk):
                self.set_x(self.l_margin)
                self.multi_cell(width, h, text[i : i + max_chunk])
            return
        self.multi_cell(width, h, text)

    def header(self) -> None:
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, "P4 Prediction-Time Audit", align="R", new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def footer(self) -> None:
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

    def write_line(self, line: str) -> None:
        stripped = sanitize(line.rstrip())
        if not stripped:
            self.ln(3)
            return
        if stripped.startswith("# "):
            self.ln(2)
            self.set_font("Helvetica", "B", 16)
            self.set_text_color(20, 20, 20)
            self.safe_multi_cell(0, 8, stripped[2:])
            return
        if stripped.startswith("## "):
            self.ln(2)
            self.set_font("Helvetica", "B", 13)
            self.set_text_color(30, 30, 30)
            self.safe_multi_cell(0, 7, stripped[3:])
            return
        if stripped.startswith("### "):
            self.ln(1)
            self.set_font("Helvetica", "B", 11)
            self.set_text_color(40, 40, 40)
            self.safe_multi_cell(0, 6, stripped[4:])
            return
        if stripped.startswith("```"):
            return
        if stripped.startswith("|"):
            self.set_font("Courier", "", 6.5)
            self.set_text_color(30, 30, 30)
            self.safe_multi_cell(0, 3.5, stripped)
            return
        if stripped.startswith(("- ", "* ")):
            self.set_font("Helvetica", "", 10)
            self.set_text_color(30, 30, 30)
            self.safe_multi_cell(0, 5, "  " + stripped.replace("**", "").replace("`", ""))
            return
        self.set_font("Helvetica", "", 10)
        self.set_text_color(30, 30, 30)
        self.safe_multi_cell(0, 5, stripped.replace("**", "").replace("`", ""))


def main() -> None:
    text = MD_PATH.read_text(encoding="utf-8")
    pdf = AuditPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(15, 15, 15)
    pdf.add_page()
    for line in text.splitlines():
        pdf.write_line(line)
    pdf.output(str(PDF_PATH))
    print(f"PDF written to: {PDF_PATH}")
    print(f"Size: {PDF_PATH.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
