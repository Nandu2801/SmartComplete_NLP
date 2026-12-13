import html
import re
from pathlib import Path
from typing import List

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "report"


def inline_markup(text: str) -> str:
    escaped = html.escape(text.strip(), quote=False)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"`(.+?)`", r"<font name='Courier'>\1</font>", escaped)
    escaped = re.sub(r"\*(.+?)\*", r"<i>\1</i>", escaped)
    return escaped


def make_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle", parent=styles["Title"], fontSize=20,
        leading=25, alignment=TA_CENTER, textColor=colors.HexColor("#15324b"),
        spaceAfter=12,
    ))
    styles.add(ParagraphStyle(
        name="SectionHeading", parent=styles["Heading1"], fontSize=15,
        leading=19, textColor=colors.HexColor("#176b87"), spaceBefore=12,
        spaceAfter=7, keepWithNext=True,
    ))
    styles.add(ParagraphStyle(
        name="SubHeading", parent=styles["Heading2"], fontSize=12,
        leading=15, textColor=colors.HexColor("#23556c"), spaceBefore=8,
        spaceAfter=5, keepWithNext=True,
    ))
    styles.add(ParagraphStyle(
        name="BodyTextCustom", parent=styles["BodyText"], fontSize=9.5,
        leading=14, spaceAfter=7,
    ))
    styles.add(ParagraphStyle(
        name="TableCell", parent=styles["BodyText"], fontSize=8,
        leading=10, spaceAfter=0,
    ))
    styles.add(ParagraphStyle(
        name="SmallCaption", parent=styles["BodyText"], fontSize=8,
        leading=10, textColor=colors.HexColor("#555555"),
    ))
    return styles


def split_table_row(line: str) -> List[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def markdown_story(markdown_path: Path, styles):
    lines = markdown_path.read_text(encoding="utf-8").splitlines()
    story = []
    paragraph_lines = []

    def flush_paragraph():
        if paragraph_lines:
            text = " ".join(line.strip() for line in paragraph_lines)
            story.append(Paragraph(inline_markup(text), styles["BodyTextCustom"]))
            paragraph_lines.clear()

    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            flush_paragraph()
            index += 1
            continue

        image_match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line)
        if image_match:
            flush_paragraph()
            alt_text, target = image_match.groups()
            image_path = (markdown_path.parent / target).resolve()
            if not image_path.is_file():
                raise FileNotFoundError(f"Image referenced by report was not found: {image_path}")
            image = Image(str(image_path))
            max_width = 165 * mm
            max_height = 115 * mm
            scale = min(max_width / image.imageWidth, max_height / image.imageHeight, 1)
            image.drawWidth = image.imageWidth * scale
            image.drawHeight = image.imageHeight * scale
            story.extend([image, Paragraph(inline_markup(alt_text), styles["SmallCaption"]), Spacer(1, 5)])
            index += 1
            continue

        if line.startswith("|") and index + 1 < len(lines) and lines[index + 1].strip().startswith("|"):
            flush_paragraph()
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index].strip())
                index += 1
            rows = []
            for row in table_lines:
                cells = split_table_row(row)
                if all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells):
                    continue
                rows.append([
                    Paragraph(inline_markup(cell), styles["TableCell"])
                    for cell in cells
                ])
            if rows:
                table = Table(rows, repeatRows=1, hAlign="LEFT")
                table.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dcecf2")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#15324b")),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#9aadb5")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]))
                story.extend([table, Spacer(1, 8)])
            continue

        heading = re.match(r"^(#{1,3})\s+(.+)$", line)
        if heading:
            flush_paragraph()
            depth = len(heading.group(1))
            style = styles["ReportTitle"] if depth == 1 and not story else (
                styles["SectionHeading"] if depth <= 2 else styles["SubHeading"]
            )
            story.append(Paragraph(inline_markup(heading.group(2)), style))
            index += 1
            continue

        if line.startswith("- ") or re.match(r"^\d+\.\s", line):
            flush_paragraph()
            item = re.sub(r"^(?:-\s+|\d+\.\s+)", "", line)
            story.append(Paragraph("&bull;&nbsp;&nbsp;" + inline_markup(item), styles["BodyTextCustom"]))
            index += 1
            continue

        if line.startswith("```"):
            flush_paragraph()
            code_lines = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(html.escape(lines[index]))
                index += 1
            story.append(Paragraph("<br/>".join(code_lines), styles["Code"]))
            index += 1
            continue

        paragraph_lines.append(line)
        index += 1

    flush_paragraph()
    return story


def add_page_number(canvas, document):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#c8d6dc"))
    canvas.line(20 * mm, 16 * mm, 190 * mm, 16 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#55656b"))
    canvas.drawString(20 * mm, 10 * mm, "SmartComplete | NLP Assignment 1")
    canvas.drawRightString(190 * mm, 10 * mm, f"Page {document.page}")
    canvas.restoreState()


def export(source_name: str, output_name: str) -> None:
    source = REPORT_DIR / source_name
    output = REPORT_DIR / output_name
    styles = make_styles()
    document = SimpleDocTemplate(
        str(output), pagesize=A4, rightMargin=20 * mm, leftMargin=20 * mm,
        topMargin=18 * mm, bottomMargin=22 * mm, title=source.stem,
        author="SmartComplete NLP Assignment",
    )
    document.build(
        markdown_story(source, styles),
        onFirstPage=add_page_number,
        onLaterPages=add_page_number,
    )
    print(f"Created {output.relative_to(ROOT)} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    export("numerical_solutions.md", "numerical_solutions.pdf")
    export("SmartComplete_Final_Report.md", "SmartComplete_Final_Report.pdf")
