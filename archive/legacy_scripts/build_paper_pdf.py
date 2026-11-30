#!/usr/bin/env python3
"""Render the content-first Markdown paper draft as a polished PDF."""
from __future__ import annotations

import html
import re
from pathlib import Path
_REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    ListFlowable,
    ListItem,
    LongTable,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    TableStyle,
)


WS = _REPO
SOURCE = WS / "paper" / "DRAFT_common_component_k0.md"
OUTPUT = WS / "output" / "pdf" / "common_component_k0_content_draft.pdf"

NAVY = colors.HexColor("#17324D")
BLUE = colors.HexColor("#2F6B8A")
PALE = colors.HexColor("#EAF2F7")
GRID = colors.HexColor("#B9C8D3")
TEXT = colors.HexColor("#202932")
MUTED = colors.HexColor("#566573")


def ascii_dashes(s: str) -> str:
    replacements = {
        "\u2011": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-",
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2265": ">=", "\u2264": "<=", "\u2248": "~", "\u2261": "=",
        "\u0394": "Delta", "\u00d7": "x", "\u00a0": " ",
    }
    for source, target in replacements.items():
        s = s.replace(source, target)
    return s


def latex_plain(s: str) -> str:
    compact = re.sub(r"\s+", " ", s).strip()
    # These display equations are deliberately rendered in readable ASCII.  This
    # avoids fragile nested-LaTeX parsing and keeps the content draft portable.
    if compact.startswith(r"s_i = q^\top d_i"):
        return "s_i = q^T d_i"
    if compact.startswith(r"z_i ="):
        return "z_i = (s_max - s_i) / sd(s)"
    if compact.startswith(r"S_T(q) ="):
        return "S_T(q) = sum_{i=1}^N exp(-z_i / T_c)"
    if compact.startswith(r"T_c ="):
        return "T_c = sqrt(mu_c / (1 - mu_c))"
    if compact.startswith(r"\widehat K(q)="):
        return "K_hat(q) = max(1, ceil(S_Tc(q) * N_ref / N_c))"

    replacements = {
        r"\operatorname{sd}": "sd",
        r"\mathrm{ref}": "ref",
        r"\mathrm{local}": "local",
        r"\text": "",
        r"\mu": "mu",
        r"\pi": "pi",
        r"\top": "T",
        r"\sum": "sum",
        r"\exp": "exp",
        r"\ceil": "ceil",
        r"\operatorname{clip}": "clip",
        r"\in": "in",
        r"\{": "{",
        r"\}": "}",
        r"\left": "",
        r"\right": "",
        r"\,": " ",
    }
    for a, b in replacements.items():
        s = s.replace(a, b)
    # Convert the small set of fractions used in this draft.
    while True:
        m = re.search(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", s)
        if not m:
            break
        s = s[:m.start()] + f"({m.group(1)})/({m.group(2)})" + s[m.end():]
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = re.sub(r"_\{([^{}]+)\}", r"_\1", s)
    s = re.sub(r"\^\{([^{}]+)\}", r"^\1", s)
    s = s.replace("\\", "")
    return ascii_dashes(s.strip())


def inline_markup(s: str) -> str:
    s = ascii_dashes(s)
    math_parts: list[str] = []

    def stash_math(m):
        math_parts.append(latex_plain(m.group(1)))
        return f"@@MATH{len(math_parts)-1}@@"

    s = re.sub(r"\\\((.*?)\\\)", stash_math, s)
    s = html.escape(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`(.+?)`", r'<font name="Courier">\1</font>', s)
    s = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<i>\1</i>", s)
    for i, value in enumerate(math_parts):
        s = s.replace(f"@@MATH{i}@@", f'<font name="Courier">{html.escape(value)}</font>')
    return s


def parse_table(lines: list[str], styles, width: float):
    raw = []
    for line in lines:
        raw.append([c.strip() for c in line.strip().strip("|").split("|")])
    if len(raw) > 1 and all(re.fullmatch(r":?-{3,}:?", c) for c in raw[1]):
        raw.pop(1)
    ncols = len(raw[0])
    font_size = 6.2 if ncols >= 7 else 7.0 if ncols >= 5 else 7.8
    leading = font_size + 1.8
    cell_style = ParagraphStyle("tablecell", parent=styles["BodyText"], fontName="Helvetica",
                                fontSize=font_size, leading=leading, textColor=TEXT, spaceAfter=0)
    head_style = ParagraphStyle("tablehead", parent=cell_style, fontName="Helvetica-Bold",
                                textColor=colors.white, alignment=TA_LEFT)
    data = []
    for r, row in enumerate(raw):
        if len(row) != ncols:
            row += [""] * (ncols - len(row))
        data.append([Paragraph(inline_markup(c), head_style if r == 0 else cell_style) for c in row])
    # Content-aware widths with caps so one prose column cannot consume the page.
    max_chars = [max(len(row[c]) for row in raw) for c in range(ncols)]
    weights = [min(max(x, 8), 28 if ncols >= 6 else 42) for x in max_chars]
    total = sum(weights)
    col_widths = [width * x / total for x in weights]
    table = LongTable(data, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.35, GRID),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F8FA")]),
    ]))
    return table


def page_decor(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(GRID)
    canvas.setLineWidth(0.4)
    canvas.line(doc.leftMargin, 0.55 * inch, LETTER[0] - doc.rightMargin, 0.55 * inch)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(doc.leftMargin, 0.35 * inch, "Common-component K0 - content draft")
    canvas.drawRightString(LETTER[0] - doc.rightMargin, 0.35 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    text = SOURCE.read_text(encoding="utf-8")
    lines = text.splitlines()
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("TitleCustom", parent=styles["Title"], fontName="Helvetica-Bold",
                              fontSize=22, leading=26, textColor=NAVY, alignment=TA_CENTER,
                              spaceAfter=14))
    styles.add(ParagraphStyle("Meta", parent=styles["Normal"], fontName="Helvetica",
                              fontSize=9.2, leading=13, textColor=MUTED, alignment=TA_CENTER,
                              spaceAfter=3))
    styles.add(ParagraphStyle("H1", parent=styles["Heading1"], fontName="Helvetica-Bold",
                              fontSize=15, leading=18, textColor=NAVY, spaceBefore=14,
                              spaceAfter=7, keepWithNext=True))
    styles.add(ParagraphStyle("H2", parent=styles["Heading2"], fontName="Helvetica-Bold",
                              fontSize=11.5, leading=14, textColor=BLUE, spaceBefore=10,
                              spaceAfter=5, keepWithNext=True))
    styles.add(ParagraphStyle("H3", parent=styles["Heading3"], fontName="Helvetica-BoldOblique",
                              fontSize=10, leading=12, textColor=BLUE, spaceBefore=8,
                              spaceAfter=4, keepWithNext=True))
    styles.add(ParagraphStyle("Body", parent=styles["BodyText"], fontName="Helvetica",
                              fontSize=9.1, leading=12.5, textColor=TEXT, alignment=TA_JUSTIFY,
                              spaceAfter=6, allowWidows=0, allowOrphans=0))
    styles.add(ParagraphStyle("Quote", parent=styles["BodyText"], fontName="Helvetica-Oblique",
                              fontSize=9, leading=12.5, textColor=NAVY, leftIndent=14,
                              rightIndent=8, borderColor=BLUE, borderWidth=1.5,
                              borderPadding=7, backColor=PALE, spaceBefore=5, spaceAfter=8))
    styles.add(ParagraphStyle("Equation", parent=styles["BodyText"], fontName="Courier",
                              fontSize=9, leading=12, alignment=TA_CENTER, textColor=NAVY,
                              backColor=colors.HexColor("#F6F8FA"), borderPadding=6,
                              spaceBefore=5, spaceAfter=8))
    styles.add(ParagraphStyle("BulletBody", parent=styles["BodyText"], fontName="Helvetica",
                              fontSize=9, leading=12, textColor=TEXT, spaceAfter=2))

    doc = BaseDocTemplate(str(OUTPUT), pagesize=LETTER, leftMargin=0.62 * inch,
                          rightMargin=0.62 * inch, topMargin=0.62 * inch, bottomMargin=0.72 * inch,
                          title="How Much Context Does a Query Need?", author="Research working draft")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
    doc.addPageTemplates([PageTemplate(id="paper", frames=[frame], onPage=page_decor)])

    story = []
    i = 0
    first_heading = True
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.startswith("# ") and first_heading:
            story.append(Spacer(1, 0.55 * inch))
            story.append(Paragraph(inline_markup(line[2:]), styles["TitleCustom"]))
            first_heading = False
            i += 1
            continue
        if line.startswith("**") and line.endswith("**") and i < 8:
            story.append(Paragraph(inline_markup(line), styles["Meta"]))
            i += 1
            continue
        if line.startswith("#### "):
            story.append(Paragraph(inline_markup(line[5:]), styles["H3"]))
            i += 1
            continue
        if line.startswith("### "):
            story.append(Paragraph(inline_markup(line[4:]), styles["H2"]))
            i += 1
            continue
        if line.startswith("## "):
            heading = line[3:]
            if heading.startswith("Appendix A"):
                story.append(PageBreak())
            story.append(Paragraph(inline_markup(heading), styles["H1"]))
            i += 1
            continue
        if line.startswith("> "):
            story.append(Paragraph(inline_markup(line[2:]), styles["Quote"]))
            i += 1
            continue
        if line == r"\[":
            eq = []
            i += 1
            while i < len(lines) and lines[i].strip() != r"\]":
                eq.append(lines[i].strip())
                i += 1
            i += 1
            story.append(Paragraph(html.escape(latex_plain(" ".join(eq))), styles["Equation"]))
            continue
        if line.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            story.append(Spacer(1, 3))
            story.append(parse_table(table_lines, styles, doc.width))
            story.append(Spacer(1, 7))
            continue
        if line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(ListItem(Paragraph(inline_markup(lines[i][2:]), styles["BulletBody"]),
                                      leftIndent=12))
                i += 1
            story.append(ListFlowable(items, bulletType="bullet", start="circle", leftIndent=18,
                                      bulletFontName="Helvetica", bulletFontSize=6, spaceAfter=6))
            continue
        # Merge ordinary consecutive lines into one paragraph.
        para = [line]
        i += 1
        while i < len(lines):
            nxt = lines[i].rstrip()
            if not nxt.strip():
                i += 1
                break
            if nxt.startswith(("#", "|", "- ", "> ")) or nxt == r"\[":
                break
            para.append(nxt)
            i += 1
        story.append(Paragraph(inline_markup(" ".join(para)), styles["Body"]))

    doc.build(story)
    print(OUTPUT)


if __name__ == "__main__":
    build()
