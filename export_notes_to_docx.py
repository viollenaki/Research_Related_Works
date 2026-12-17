#!/usr/bin/env python3
"""
Academic Two-Column DOCX Compiler with Native OMML Equations
Matches the exact typography, two-column layout, and native Word equation rendering of:
'05112026Why_Quantum_Neural_Networks_Are_Hard_to_Train.docx'
"""

import os
import re
import glob
import lxml.etree as etree
from latex2mathml.converter import convert as latex_to_mathml
import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

# Locate XSLT stylesheet for MathML -> OMML conversion
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
XSLT_CANDIDATES = [
    os.path.join(SCRIPT_DIR, "MML2OMML.XSL"),
    "/mnt/c/Program Files/Microsoft Office/root/Office16/MML2OMML.XSL",
    "/mnt/c/Program Files (x86)/Microsoft Office/root/Office16/MML2OMML.XSL",
    "C:\\Program Files\\Microsoft Office\\root\\Office16\\MML2OMML.XSL"
]

XSLT_PATH = None
for cand in XSLT_CANDIDATES:
    if os.path.exists(cand):
        XSLT_PATH = cand
        break

if XSLT_PATH:
    xslt_doc = etree.parse(XSLT_PATH)
    transform = etree.XSLT(xslt_doc)
else:
    transform = None
    print("Warning: MML2OMML.XSL not found. Native OMML math will use fallback text formatting.")

def preprocess_latex(latex_str: str) -> str:
    """Cleans up common LaTeX macros for reliable MathML conversion."""
    s = latex_str.strip()
    s = re.sub(r"\\text\{([^}]+)\}", r"\\mathrm{\1}", s)
    s = s.replace(r"\mathbb{R}", r"\mathbf{R}").replace(r"\mathbb{C}", r"\mathbf{C}")
    s = s.replace(r"\mathbb{E}", r"\mathbf{E}").replace(r"\mathbb{Z}", r"\mathbf{Z}")
    s = s.replace(r"\mathbb{SU}", r"\mathbf{SU}").replace(r"\mathbb{I}", r"\mathbf{I}")
    s = s.replace(r"\bar{j}", r"j")
    s = s.replace(r"\dagger", r"^{\dagger}")
    return s

def get_omml_element(latex_str: str, is_display: bool = False):
    """Converts a LaTeX math string into a native Word OMML XML element."""
    clean_tex = preprocess_latex(latex_str)
    mml_str = latex_to_mathml(clean_tex)
    mml_tree = etree.fromstring(mml_str)
    omml_tree = transform(mml_tree)
    omml_str = etree.tostring(omml_tree, encoding="unicode")
    
    if is_display:
        xml = f'<m:oMathPara xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">{omml_str}</m:oMathPara>'
    else:
        xml = omml_str
    return parse_xml(xml)

def add_mixed_text_and_math(paragraph, text: str, base_font_size: float = 10.0, default_bold: bool = False):
    """
    Parses a paragraph string containing inline $...$, bold **...**, italics *...*, and plain text.
    Inline equations are converted to native OMML and appended directly in sequence.
    """
    # Split by inline math: $...$
    tokens = re.split(r"(\$[^\$\n]+?\$)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("$") and tok.endswith("$") and len(tok) > 2:
            math_code = tok[1:-1].strip()
            try:
                omml_elem = get_omml_element(math_code, is_display=False)
                paragraph._p.append(omml_elem)
            except Exception as e:
                # Fallback to plain text run
                r = paragraph.add_run(math_code)
                r.font.name = "Times New Roman"
                r.font.size = Pt(base_font_size)
                r.italic = True
        else:
            # Parse markdown bold / italic / code
            sub_tokens = re.split(r"(\*\*.*?\*\*|\*.*?\*|`.*?`)", tok)
            for sub in sub_tokens:
                if not sub:
                    continue
                if sub.startswith("**") and sub.endswith("**") and len(sub) >= 4:
                    r = paragraph.add_run(sub[2:-2])
                    r.bold = True
                    r.font.name = "Times New Roman"
                    r.font.size = Pt(base_font_size)
                elif sub.startswith("*") and sub.endswith("*") and len(sub) >= 2:
                    r = paragraph.add_run(sub[1:-1])
                    r.italic = True
                    r.font.name = "Times New Roman"
                    r.font.size = Pt(base_font_size)
                    if default_bold:
                        r.bold = True
                elif sub.startswith("`") and sub.endswith("`") and len(sub) >= 2:
                    r = paragraph.add_run(sub[1:-1])
                    r.font.name = "Consolas"
                    r.font.size = Pt(base_font_size * 0.9)
                else:
                    r = paragraph.add_run(sub)
                    r.font.name = "Times New Roman"
                    r.font.size = Pt(base_font_size)
                    if default_bold:
                        r.bold = True

def set_two_columns(section, col_num=2, col_space_dxa=360):
    """Applies exact Word two-column layout XML to section (360 dxa = 0.25 in)."""
    sectPr = section._sectPr
    cols = sectPr.xpath("./w:cols")
    if cols:
        cols[0].set(qn("w:num"), str(col_num))
        cols[0].set(qn("w:space"), str(col_space_dxa))
    else:
        new_cols = parse_xml(f'<w:cols {nsdecls("w")} w:num="{col_num}" w:space="{col_space_dxa}"/>')
        sectPr.append(new_cols)

def render_paper_style_table(doc, table_lines):
    """Renders table matching Table 1 of Akbar Sharipov's paper (Times New Roman, 8-8.5pt, clean borders).
    For wide tables (more than 4 columns), automatically spans full page width (single-column section)
    and then smoothly resumes two-column layout.
    """
    rows_data = []
    for line in table_lines:
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if all(re.match(r"^:?-+:?$", c) for c in cells if c):
            continue
        rows_data.append(cells)

    if not rows_data:
        return

    n_rows = len(rows_data)
    n_cols = max(len(r) for r in rows_data)

    is_wide = (n_cols > 4)

    # For wide tables, create a continuous single-column section spanning both columns
    if is_wide:
        sec_table = doc.add_section(WD_SECTION_START.CONTINUOUS)
        sec_table.top_margin = Pt(54)
        sec_table.bottom_margin = Pt(54)
        sec_table.left_margin = Pt(54)
        sec_table.right_margin = Pt(54)
        set_two_columns(sec_table, col_num=1)

    table = doc.add_table(rows=n_rows, cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="E0E0E0"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)

    for row_idx, r_data in enumerate(rows_data):
        row = table.rows[row_idx]
        is_header = (row_idx == 0)

        for col_idx in range(n_cols):
            cell = row.cells[col_idx]
            val = r_data[col_idx] if col_idx < len(r_data) else ""
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if is_header else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)

            if is_header:
                # Shading for header
                tcPr = cell._tc.get_or_add_tcPr()
                shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F4F4F4"/>')
                tcPr.append(shd)

            add_mixed_text_and_math(p, val, base_font_size=8.5 if is_header else 8.0, default_bold=is_header)

    p_after = doc.add_paragraph()
    p_after.paragraph_format.space_after = Pt(4)

    # Resume 2 columns if we broke out for a wide table
    if is_wide:
        sec_resume = doc.add_section(WD_SECTION_START.CONTINUOUS)
        sec_resume.top_margin = Pt(54)
        sec_resume.bottom_margin = Pt(54)
        sec_resume.left_margin = Pt(54)
        sec_resume.right_margin = Pt(54)
        set_two_columns(sec_resume, col_num=2, col_space_dxa=360)
