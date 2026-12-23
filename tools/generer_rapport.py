"""Génère reports/rapport_technique.docx à partir de reports/rapport_technique.md.

Le script convertit un sous-ensemble Markdown (titres, paragraphes, listes,
tableaux, blocs de code, citations) en un document Word mis en forme pour
l'ENIAD Berkane. Les mentions « à compléter » sont surlignées en jaune afin
d'être repérées facilement avant l'export PDF.

Usage :
    python tools/generer_rapport.py
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
MARKDOWN_PATH = ROOT / "reports" / "rapport_technique.md"
DOCX_PATH = ROOT / "reports" / "rapport_technique.docx"

DARK_BLUE = RGBColor(0x1F, 0x38, 0x64)
MEDIUM_BLUE = RGBColor(0x2E, 0x54, 0x96)
ORANGE = RGBColor(0xC5, 0x5A, 0x11)
GRAY = RGBColor(0x59, 0x59, 0x59)
BLACK = RGBColor(0x1A, 0x1A, 0x1A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

PLACEHOLDER_RE = re.compile(r"([àÀ]\s+compléter)")
INLINE_RE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|[àÀ]\s+compléter)")

VERSION_DATE = "20/12/2026"


# ---------------------------------------------------------------------------
# Utilitaires XML bas niveau (trames, bordures, champs Word)
# ---------------------------------------------------------------------------
# Ordre impose par le schema WordprocessingML pour les elements enfants.
PPR_ORDER = (
    "w:pStyle",
    "w:keepNext",
    "w:keepLines",
    "w:pageBreakBefore",
    "w:framePr",
    "w:widowControl",
    "w:numPr",
    "w:suppressLineNumbers",
    "w:pBdr",
    "w:shd",
    "w:tabs",
    "w:suppressAutoHyphens",
    "w:kinsoku",
    "w:wordWrap",
    "w:overflowPunct",
    "w:topLinePunct",
    "w:autoSpaceDE",
    "w:autoSpaceDN",
    "w:bidi",
    "w:adjustRightInd",
    "w:snapToGrid",
    "w:spacing",
    "w:ind",
    "w:contextualSpacing",
    "w:mirrorIndents",
    "w:suppressOverlap",
    "w:jc",
    "w:textDirection",
    "w:textAlignment",
    "w:textboxTightWrap",
    "w:outlineLvl",
    "w:divId",
    "w:cnfStyle",
    "w:rPr",
    "w:sectPr",
    "w:pPrChange",
)
RPR_ORDER = (
    "w:rStyle",
    "w:rFonts",
    "w:b",
    "w:bCs",
    "w:i",
    "w:iCs",
    "w:caps",
    "w:smallCaps",
    "w:strike",
    "w:dstrike",
    "w:outline",
    "w:shadow",
    "w:emboss",
    "w:imprint",
    "w:noProof",
    "w:snapToGrid",
    "w:vanish",
    "w:webHidden",
    "w:color",
    "w:spacing",
    "w:w",
    "w:kern",
    "w:position",
    "w:sz",
    "w:szCs",
    "w:highlight",
    "w:u",
    "w:effect",
    "w:bdr",
    "w:shd",
    "w:fitText",
    "w:vertAlign",
    "w:rtl",
    "w:cs",
    "w:em",
    "w:lang",
    "w:eastAsianLayout",
    "w:specVanish",
    "w:oMath",
)
TCPR_ORDER = (
    "w:cnfStyle",
    "w:tcW",
    "w:gridSpan",
    "w:hMerge",
    "w:vMerge",
    "w:tcBorders",
    "w:shd",
    "w:noWrap",
    "w:tcMar",
    "w:textDirection",
    "w:tcFitText",
    "w:vAlign",
    "w:hideMark",
    "w:headers",
    "w:cellIns",
    "w:cellDel",
    "w:cellMerge",
    "w:tcPrChange",
)


def _insert_ordered(parent, child, order: tuple[str, ...]) -> None:
    """Insère ``child`` dans ``parent`` en respectant l'ordre du schema OOXML."""
    tag_index = order.index(child.tag.replace("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}", "w:"))
    successors = order[tag_index + 1 :]
    existing = parent.find(child.tag)
    if existing is not None:
        parent.remove(existing)
    parent.insert_element_before(child, *successors)


def _make_shading(fill_hex: str) -> OxmlElement:
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), fill_hex)
    return shading


def shade_paragraph(paragraph, fill_hex: str) -> None:
    _insert_ordered(paragraph._p.get_or_add_pPr(), _make_shading(fill_hex), PPR_ORDER)


def shade_run(run, fill_hex: str) -> None:
    _insert_ordered(run._r.get_or_add_rPr(), _make_shading(fill_hex), RPR_ORDER)


def shade_cell(cell, fill_hex: str) -> None:
    _insert_ordered(cell._tc.get_or_add_tcPr(), _make_shading(fill_hex), TCPR_ORDER)


def set_paragraph_border(paragraph, side: str = "left", color: str = "1F3864", size: int = 18) -> None:
    """Ajoute une bordure (gauche, bas, ...) à un paragraphe."""
    p_pr = paragraph._p.get_or_add_pPr()
    borders = p_pr.find(qn("w:pBdr"))
    if borders is None:
        borders = OxmlElement("w:pBdr")
        _insert_ordered(p_pr, borders, PPR_ORDER)
    border = OxmlElement(f"w:{side}")
    border.set(qn("w:val"), "single")
    border.set(qn("w:sz"), str(size))
    border.set(qn("w:space"), "6")
    border.set(qn("w:color"), color)
    # Ordre des cotes dans pBdr : top, left, bottom, right, between, bar.
    side_order = ("top", "left", "bottom", "right", "between", "bar")
    successors = ["w:" + name for name in side_order[side_order.index(side) + 1 :]]
    successor = next((borders.find(qn(name)) for name in successors if borders.find(qn(name)) is not None), None)
    if successor is not None:
        successor.addprevious(border)
    else:
        borders.append(border)


def set_repeat_header(row) -> None:
    """Répète la ligne d'en-tête d'un tableau sur chaque page."""
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def add_field(paragraph, field_name: str, color: RGBColor = GRAY, size: float = 8.5) -> None:
    """Insère un champ Word simple (PAGE, NUMPAGES) dans un paragraphe."""

    def _run_with(element: OxmlElement) -> None:
        run = paragraph.add_run()
        run.font.size = Pt(size)
        run.font.color.rgb = color
        run.font.name = "Calibri"
        run._r.append(element)

    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    _run_with(begin)

    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {field_name} "
    _run_with(instr)

    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    _run_with(separate)

    placeholder = paragraph.add_run("1")
    placeholder.font.size = Pt(size)
    placeholder.font.color.rgb = color
    placeholder.font.name = "Calibri"

    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    _run_with(end)


# ---------------------------------------------------------------------------
# Styles et mise en page
# ---------------------------------------------------------------------------
def configure_document(document: Document) -> None:
    section = document.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    section.header_distance = Cm(1.0)
    section.footer_distance = Cm(1.0)
    section.different_first_page_header_footer = True

    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = BLACK
    r_pr = normal.element.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:eastAsia"), "Calibri")
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.12
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    heading_specs = {
        "Heading 1": (16, DARK_BLUE, 16, 6),
        "Heading 2": (12.5, MEDIUM_BLUE, 11, 4),
        "Heading 3": (11, DARK_BLUE, 8, 3),
    }
    for style_name, (size, color, before, after) in heading_specs.items():
        style = document.styles[style_name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.italic = False
        style.font.color.rgb = color
        style_r_pr = style.element.get_or_add_rPr()
        fonts = style_r_pr.find(qn("w:rFonts"))
        if fonts is None:
            fonts = OxmlElement("w:rFonts")
            style_r_pr.append(fonts)
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            fonts.set(qn(attr), "Calibri")
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        style.paragraph_format.line_spacing = 1.0

    # En-tête et pied de page des pages courantes (pas la page de garde).
    header = section.header
    header_paragraph = header.paragraphs[0]
    header_paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = header_paragraph.add_run(
        "ENIAD Berkane  |  Rapport technique  |  Reconnaissance de gestes de la main en temps réel"
    )
    run.font.size = Pt(8.5)
    run.font.color.rgb = GRAY
    run.font.name = "Calibri"
    set_paragraph_border(header_paragraph, side="bottom", color="BFBFBF", size=6)

    footer = section.footer
    footer_paragraph = footer.paragraphs[0]
    footer_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    label = footer_paragraph.add_run("Page ")
    label.font.size = Pt(8.5)
    label.font.color.rgb = GRAY
    label.font.name = "Calibri"
    add_field(footer_paragraph, "PAGE")
    separator = footer_paragraph.add_run(" / ")
    separator.font.size = Pt(8.5)
    separator.font.color.rgb = GRAY
    add_field(footer_paragraph, "NUMPAGES")


# ---------------------------------------------------------------------------
# Rendu du texte enrichi (gras, code, « à compléter » surligné)
# ---------------------------------------------------------------------------
def add_highlighted_run(paragraph, text: str, size: float | None, bold: bool = False, color: RGBColor | None = None):
    run = paragraph.add_run(text)
    run.font.highlight_color = WD_COLOR_INDEX.YELLOW
    if bold:
        run.bold = True
    if size is not None:
        run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = color
    return run


def add_inline_runs(
    paragraph,
    text: str,
    *,
    size: float | None = None,
    bold: bool = False,
    color: RGBColor | None = None,
    italic: bool = False,
) -> None:
    """Ajoute du texte Markdown inline (gras, code, placeholder surligné)."""
    for token in INLINE_RE.split(text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**") and len(token) > 4:
            inner = token[2:-2]
            for part in PLACEHOLDER_RE.split(inner):
                if not part:
                    continue
                if PLACEHOLDER_RE.fullmatch(part):
                    add_highlighted_run(paragraph, part, size, bold=True, color=color)
                else:
                    run = paragraph.add_run(part)
                    run.bold = True
                    run.italic = italic
                    if size is not None:
                        run.font.size = Pt(size)
                    if color is not None:
                        run.font.color.rgb = color
            continue
        if token.startswith("`") and token.endswith("`") and len(token) > 2:
            inner = token[1:-1]
            for part in PLACEHOLDER_RE.split(inner):
                if not part:
                    continue
                run = paragraph.add_run(part)
                run.font.name = "Consolas"
                r_pr = run._r.get_or_add_rPr()
                r_fonts = r_pr.find(qn("w:rFonts"))
                if r_fonts is None:
                    r_fonts = OxmlElement("w:rFonts")
                    r_pr.append(r_fonts)
                for attr in ("w:ascii", "w:hAnsi", "w:cs"):
                    r_fonts.set(qn(attr), "Consolas")
                run.font.size = Pt((size or 10.5) - 1.2)
                run.font.color.rgb = DARK_BLUE
                run.bold = bold
                shade_run(run, "EEF2F7")
            continue
        if PLACEHOLDER_RE.fullmatch(token):
            add_highlighted_run(paragraph, token, size, bold=bold, color=color)
            continue
        run = paragraph.add_run(token)
        run.bold = bold
        run.italic = italic
        if size is not None:
            run.font.size = Pt(size)
        if color is not None:
            run.font.color.rgb = color


# ---------------------------------------------------------------------------
# Page de garde
# ---------------------------------------------------------------------------
def add_spacer(document: Document, points: float = 12) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.0
    run = paragraph.add_run("")
    run.font.size = Pt(points)


def _centered_paragraph(
    document: Document,
    text: str,
    *,
    size: float,
    bold: bool = False,
    color: RGBColor | None = None,
    italic: bool = False,
    space_after: float = 4,
    font: str = "Calibri",
):
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(space_after)
    paragraph.paragraph_format.space_before = Pt(0)
    run = paragraph.add_run(text)
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.name = font
    if color is not None:
        run.font.color.rgb = color
    return paragraph


def build_cover(document: Document) -> None:
    add_spacer(document, 30)
    _centered_paragraph(document, "UNIVERSITÉ MOHAMMED Ier — OUJDA", size=12, bold=True, color=GRAY, space_after=4)
    _centered_paragraph(document, "ENIAD BERKANE", size=22, bold=True, color=DARK_BLUE, space_after=2)
    _centered_paragraph(
        document, "Mini-projet de Vision artificielle", size=12, bold=True, color=ORANGE, space_after=10
    )
    rule = document.add_paragraph()
    rule.paragraph_format.space_after = Pt(18)
    set_paragraph_border(rule, side="bottom", color="1F3864", size=12)

    add_spacer(document, 36)
    _centered_paragraph(
        document,
        "Reconnaissance de gestes de la main en temps réel",
        size=27,
        bold=True,
        color=DARK_BLUE,
        space_after=10,
    )
    _centered_paragraph(
        document,
        "Segmentation par soustraction de fond, descripteurs HOG et pixels bruts, classifieurs k-NN et SVM",
        size=12,
        italic=True,
        color=GRAY,
        space_after=8,
    )
    _centered_paragraph(document, "Rapport technique", size=13, bold=True, color=BLACK, space_after=24)
    add_spacer(document, 18)

    rows = [
        ("Réalisé par", "à compléter"),
        ("Encadrant(e)", "à compléter"),
        ("Filière et niveau", "à compléter"),
        ("Module", "Vision artificielle"),
        ("Année universitaire", "à compléter"),
        ("Dépôt Git", "à compléter"),
        ("Date de version", VERSION_DATE),
    ]
    table = document.add_table(rows=len(rows), cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.style = "Table Grid"
    widths = (Cm(5.4), Cm(8.6))
    for row_index, (label, value) in enumerate(rows):
        row = table.rows[row_index]
        for column_index, content in enumerate((label, value)):
            cell = row.cells[column_index]
            cell.width = widths[column_index]
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_before = Pt(4)
            paragraph.paragraph_format.space_after = Pt(4)
            paragraph.paragraph_format.line_spacing = 1.0
            paragraph.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
            run = paragraph.add_run(content)
            run.font.size = Pt(11)
            run.font.name = "Calibri"
            if column_index == 0:
                run.bold = True
                run.font.color.rgb = DARK_BLUE
                shade_cell(cell, "EAF0F8")
            elif PLACEHOLDER_RE.fullmatch(content):
                run.font.highlight_color = WD_COLOR_INDEX.YELLOW
            else:
                run.font.color.rgb = BLACK

    add_spacer(document, 18)
    note = document.add_paragraph()
    note.paragraph_format.left_indent = Cm(1.2)
    note.paragraph_format.right_indent = Cm(1.2)
    note.paragraph_format.space_before = Pt(6)
    note.alignment = WD_ALIGN_PARAGRAPH.LEFT
    shade_paragraph(note, "FFF8E1")
    set_paragraph_border(note, side="left", color="C55A11", size=18)
    add_inline_runs(
        note,
        "Note : les mentions « à compléter » (surlignées en jaune) seront renseignées "
        "après la collecte réelle du dataset, les expérimentations et la finalisation du projet. "
        "Aucune valeur expérimentale, capture ou observation de test physique n'est simulée.",
        size=9.5,
        color=GRAY,
        italic=True,
    )
    document.add_page_break()


# ---------------------------------------------------------------------------
# Blocs Markdown
# ---------------------------------------------------------------------------
def add_code_block(document: Document, lines: list[str]) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.left_indent = Cm(0.25)
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(8)
    paragraph.paragraph_format.line_spacing = 1.0
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    shade_paragraph(paragraph, "F3F5F8")
    set_paragraph_border(paragraph, side="left", color="1F3864", size=14)
    for index, line in enumerate(lines):
        run = paragraph.add_run(line if line else " ")
        run.font.name = "Consolas"
        r_pr = run._r.get_or_add_rPr()
        r_fonts = r_pr.find(qn("w:rFonts"))
        if r_fonts is None:
            r_fonts = OxmlElement("w:rFonts")
            r_pr.append(r_fonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs"):
            r_fonts.set(qn(attr), "Consolas")
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(0x20, 0x2A, 0x3A)
        if index < len(lines) - 1:
            run.add_break()


def add_callout(document: Document, lines: list[str]) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.left_indent = Cm(0.25)
    paragraph.paragraph_format.right_indent = Cm(0.1)
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(8)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    shade_paragraph(paragraph, "FFF8E1")
    set_paragraph_border(paragraph, side="left", color="C55A11", size=18)
    add_inline_runs(paragraph, " ".join(lines), size=10, color=BLACK)


def add_bullet_list(document: Document, items: list[str]) -> None:
    for item in items:
        paragraph = document.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.space_after = Pt(2)
        paragraph.paragraph_format.line_spacing = 1.08
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        add_inline_runs(paragraph, item)


def add_numbered_list(document: Document, items: list[str]) -> None:
    for item in items:
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.left_indent = Cm(0.75)
        paragraph.paragraph_format.first_line_indent = Cm(-0.45)
        paragraph.paragraph_format.space_after = Pt(2)
        paragraph.paragraph_format.line_spacing = 1.08
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        add_inline_runs(paragraph, item)


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _is_separator_row(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and "-" in stripped and set(stripped) <= set("|-: ")


def add_table(document: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    column_count = max(len(row) for row in rows)
    normalized = [row + [""] * (column_count - len(row)) for row in rows]
    header, body = normalized[0], normalized[1:]

    table = document.add_table(rows=len(normalized), cols=column_count)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    body_size = 8.5 if column_count >= 6 else 9.5
    header_size = 8.5 if column_count >= 6 else 9.5

    for row_index, row_values in enumerate([header] + body):
        row = table.rows[row_index]
        if row_index == 0:
            set_repeat_header(row)
        for column_index, value in enumerate(row_values):
            cell = row.cells[column_index]
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_before = Pt(2)
            paragraph.paragraph_format.space_after = Pt(2)
            paragraph.paragraph_format.line_spacing = 1.0
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            if row_index == 0:
                shade_cell(cell, "1F3864")
                add_inline_runs(paragraph, value, size=header_size, bold=True, color=WHITE)
            else:
                if row_index % 2 == 0:
                    shade_cell(cell, "F2F6FB")
                add_inline_runs(paragraph, value, size=body_size, color=BLACK)

    spacer = document.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)
    spacer.paragraph_format.line_spacing = 1.0
    spacer_run = spacer.add_run("")
    spacer_run.font.size = Pt(4)


def _is_special_start(line: str) -> bool:
    stripped = line.strip()
    return (
        not stripped
        or stripped.startswith("#")
        or stripped.startswith("```")
        or stripped.startswith("|")
        or stripped.startswith("> ")
        or stripped.startswith("- ")
        or stripped == "---"
        or re.match(r"^\d+\.\s+", stripped) is not None
    )


def render_markdown(document: Document, markdown_text: str) -> int:
    """Rend le Markdown dans le document et retourne le nombre de tableaux."""
    lines = markdown_text.splitlines()
    start_index = next(
        (index for index, line in enumerate(lines) if line.startswith("## ")),
        0,
    )
    lines = lines[start_index:]
    table_count = 0
    index = 0
    total = len(lines)

    while index < total:
        raw = lines[index]
        stripped = raw.strip()

        if not stripped:
            index += 1
            continue

        if stripped == "---":
            index += 1
            continue

        if stripped.startswith("```"):
            code_lines: list[str] = []
            index += 1
            while index < total and not lines[index].strip().startswith("```"):
                code_lines.append(lines[index].rstrip())
                index += 1
            index += 1  # fermeture
            add_code_block(document, code_lines)
            continue

        if stripped.startswith("#### "):
            document.add_heading(stripped[5:].strip(), level=3)
            index += 1
            continue
        if stripped.startswith("### "):
            document.add_heading(stripped[4:].strip(), level=2)
            index += 1
            continue
        if stripped.startswith("## "):
            heading = document.add_heading(stripped[3:].strip(), level=1)
            if heading.text.strip() != "Sommaire":
                set_paragraph_border(heading, side="bottom", color="BFD0E6", size=6)
            index += 1
            continue
        if stripped.startswith("# "):
            index += 1
            continue

        if stripped.startswith("|"):
            raw_rows: list[str] = []
            while index < total and lines[index].strip().startswith("|"):
                candidate = lines[index].strip()
                if not _is_separator_row(candidate):
                    raw_rows.append(candidate)
                index += 1
            parsed = [_split_table_row(row) for row in raw_rows]
            parsed = [row for row in parsed if any(cell for cell in row)]
            if parsed:
                add_table(document, parsed)
                table_count += 1
            continue

        if stripped.startswith("> "):
            quote_lines: list[str] = []
            while index < total and lines[index].strip().startswith(">"):
                quote_lines.append(lines[index].strip().lstrip(">").strip())
                index += 1
            add_callout(document, quote_lines)
            continue

        if stripped.startswith("- "):
            items: list[str] = []
            while index < total and lines[index].strip().startswith("- "):
                items.append(lines[index].strip()[2:].strip())
                index += 1
            add_bullet_list(document, items)
            continue

        numbered_match = re.match(r"^\d+\.\s+", stripped)
        if numbered_match:
            items = []
            while index < total:
                candidate = lines[index].strip()
                match = re.match(r"^(\d+\.)\s+(.*)$", candidate)
                if not match:
                    break
                items.append(f"{match.group(1)} {match.group(2)}")
                index += 1
            add_numbered_list(document, items)
            continue

        paragraph_lines: list[str] = []
        while index < total and not _is_special_start(lines[index]):
            paragraph_lines.append(lines[index].strip())
            index += 1
        text = " ".join(paragraph_lines)
        paragraph = document.add_paragraph()
        add_inline_runs(paragraph, text)

    return table_count


def build_report() -> Path:
    if not MARKDOWN_PATH.is_file():
        raise FileNotFoundError(f"Source Markdown introuvable : {MARKDOWN_PATH}")
    markdown_text = MARKDOWN_PATH.read_text(encoding="utf-8")

    document = Document()
    configure_document(document)
    properties = document.core_properties
    properties.title = "Reconnaissance de gestes de la main en temps réel — Rapport technique"
    properties.subject = "Mini-projet de Vision artificielle — ENIAD Berkane"
    properties.author = "ENIAD Berkane — équipe à compléter"
    properties.keywords = "vision artificielle, gestes, HOG, k-NN, SVM, OpenCV, scikit-learn"
    properties.language = "fr-FR"
    properties.comments = (
        "Rapport éditable : les mentions « à compléter » sont surlignées en jaune. "
        "Généré depuis reports/rapport_technique.md par tools/generer_rapport.py."
    )

    build_cover(document)
    table_count = render_markdown(document, markdown_text)

    DOCX_PATH.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(DOCX_PATH))
    placeholder_count = len(PLACEHOLDER_RE.findall(markdown_text))
    print(f"Rapport Word généré : {DOCX_PATH}")
    print(f"Paragraphes : {len(document.paragraphs)} | Tableaux : {len(document.tables)} (Markdown : {table_count})")
    print(f"Mentions « à compléter » surlignées : {placeholder_count} (hors page de garde)")
    return DOCX_PATH


if __name__ == "__main__":
    build_report()
