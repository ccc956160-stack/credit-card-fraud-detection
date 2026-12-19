"""Convert the final Markdown report and generated figures to a Word document."""
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "rapport_final.md"
OUTPUT = ROOT / "reports" / "rapport_final.docx"


def plain_text(text):
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return text.replace("**", "").replace("`", "").replace("*", "")


def table_cells(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def add_table(document, rows):
    table = document.add_table(rows=1, cols=len(rows[0]))
    table.style = "Light Shading Accent 1"
    for cell, value in zip(table.rows[0].cells, rows[0]):
        cell.text = plain_text(value)
    for values in rows[1:]:
        for cell, value in zip(table.add_row().cells, values):
            cell.text = plain_text(value)


def build():
    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)
    normal = document.styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = Pt(10)

    lines = REPORT.read_text(encoding="utf-8").splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if line.startswith("|"):
            raw_rows = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                current = lines[index].strip()
                cells = table_cells(current)
                if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                    raw_rows.append(cells)
                index += 1
            add_table(document, raw_rows)
            continue
        if line.startswith("# "):
            paragraph = document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = paragraph.add_run(plain_text(line[2:]))
            run.bold = True
            run.font.size = Pt(22)
            run.font.color.rgb = RGBColor(31, 78, 121)
            paragraph.paragraph_format.space_after = Pt(18)
        elif line.startswith("## "):
            document.add_heading(plain_text(line[3:]), level=1)
        elif line.startswith("### "):
            document.add_heading(plain_text(line[4:]), level=2)
        elif line.startswith("- "):
            document.add_paragraph(plain_text(line[2:]), style="List Bullet")
        elif re.match(r"\d+\.\s", line):
            document.add_paragraph(plain_text(re.sub(r"^\d+\.\s", "", line)), style="List Number")
        else:
            document.add_paragraph(plain_text(line))
            if "confusion_matrix.png" in line:
                document.add_picture(str(ROOT / "reports" / "figures" / "confusion_matrix.png"),
                                     width=Inches(5.8))
            if "pr_curves.png" in line:
                document.add_picture(str(ROOT / "reports" / "figures" / "pr_curves.png"),
                                     width=Inches(5.8))
        index += 1

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("Projet de détection de fraude — ")
    document.core_properties.title = "Détection de fraude par carte bancaire"
    document.core_properties.subject = "Rapport final de projet Machine Learning"
    document.save(OUTPUT)
    print(f"Rapport Word créé : {OUTPUT}")


if __name__ == "__main__":
    build()
