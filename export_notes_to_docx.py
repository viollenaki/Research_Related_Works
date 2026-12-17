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

def compile_academic_note_docx(md_path, docx_path):
    """
    Compiles a Markdown note into a two-column academic paper matching Akbar Sharipov's paper.
    Equations are compiled into native OMML formulas (vertical fractions, large summation, limits).
    """
    if not os.path.exists(md_path):
        return

    with open(md_path, "r", encoding="utf-8") as f:
        content = f.read()

    doc = Document()

    # Section 0: Title & Header (Single Column, 0.75 in = 54 pt margins)
    sec0 = doc.sections[0]
    sec0.top_margin = Pt(54)
    sec0.bottom_margin = Pt(54)
    sec0.left_margin = Pt(54)
    sec0.right_margin = Pt(54)

    lines = content.split("\n")
    title_text = "Quantum Neural Network Research Note"
    author_text = "Akbar Sharipov (Extension & Replication Study)"
    body_lines = []

    found_title = False
    for line in lines:
        s = line.strip()
        if not found_title and s.startswith("# "):
            title_text = s[2:].strip()
            found_title = True
        elif found_title and ("Author / Researcher:" in s or "Sharipov" in s):
            author_text = s.replace("**", "").replace("Author / Researcher:", "").strip()
        else:
            body_lines.append(line)

    # Add Title Paragraph (17pt Bold Times New Roman, Centered)
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(4)
    r_title = p_title.add_run(title_text)
    r_title.font.name = "Times New Roman"
    r_title.font.size = Pt(17)
    r_title.font.bold = True

    # Add Author Paragraph (13pt Regular Times New Roman, Centered)
    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_before = Pt(0)
    p_auth.paragraph_format.space_after = Pt(14)
    r_auth = p_auth.add_run(author_text)
    r_auth.font.name = "Times New Roman"
    r_auth.font.size = Pt(13)

    # Section 1: Body (Continuous Two-Column, 54 pt margins, 360 dxa column gap)
    sec1 = doc.add_section(WD_SECTION_START.CONTINUOUS)
    sec1.top_margin = Pt(54)
    sec1.bottom_margin = Pt(54)
    sec1.left_margin = Pt(54)
    sec1.right_margin = Pt(54)
    set_two_columns(sec1, col_num=2, col_space_dxa=360)

    in_table = False
    table_lines = []
    in_code_block = False
    code_lines = []

    i = 0
    num_lines = len(body_lines)

    while i < num_lines:
        line = body_lines[i]
        stripped = line.strip()

        # Handle Code Blocks
        if stripped.startswith("```"):
            if in_code_block:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Pt(6)
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(4)
                r = p.add_run("\n".join(code_lines))
                r.font.name = "Consolas"
                r.font.size = Pt(8.0)
                code_lines = []
                in_code_block = False
            else:
                in_code_block = True
                code_lines = []
            i += 1
            continue

        if in_code_block:
            code_lines.append(line.rstrip())
            i += 1
            continue

        # Handle Tables
        if stripped.startswith("|") and stripped.endswith("|"):
            in_table = True
            table_lines.append(stripped)
            i += 1
            continue
        elif in_table:
            render_paper_style_table(doc, table_lines)
            in_table = False
            table_lines = []

        if not stripped or stripped == "---":
            i += 1
            continue

        # Handle Display math equations: $$ ... $$
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                math_code = stripped[2:-2].strip()
                i += 1
            else:
                # Multi-line display formula
                math_buf = [stripped[2:]]
                i += 1
                while i < num_lines and not body_lines[i].strip().endswith("$$"):
                    math_buf.append(body_lines[i].strip())
                    i += 1
                if i < num_lines:
                    math_buf.append(body_lines[i].strip()[:-2])
                    i += 1
                math_code = " ".join(math_buf).strip()

            p_eq = doc.add_paragraph()
            p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_eq.paragraph_format.first_line_indent = Pt(0)
            p_eq.paragraph_format.space_before = Pt(4)
            p_eq.paragraph_format.space_after = Pt(4)
            try:
                omml_disp = get_omml_element(math_code, is_display=True)
                p_eq._p.append(omml_disp)
            except Exception as e:
                # Fallback to plain text run
                r = p_eq.add_run(math_code)
                r.font.name = "Times New Roman"
                r.font.size = Pt(10.0)
                r.italic = True
            continue

        # Headings Level 1 (Times New Roman 12pt Bold, Left-aligned, space before 8pt, space after 2pt)
        if stripped.startswith("# ") or stripped.startswith("## ") or re.match(r"^\d+\.\s+[A-Za-z]", stripped):
            heading_text = stripped.lstrip("#").strip()
            p_h = doc.add_paragraph()
            p_h.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p_h.paragraph_format.first_line_indent = Pt(0)
            p_h.paragraph_format.space_before = Pt(8)
            p_h.paragraph_format.space_after = Pt(2)
            add_mixed_text_and_math(p_h, heading_text, base_font_size=12.0, default_bold=True)
            i += 1
            continue

        # Subheadings Level 2 (Times New Roman 11pt Bold, Left-aligned)
        if stripped.startswith("### "):
            subh_text = stripped[4:].strip()
            p_sh = doc.add_paragraph()
            p_sh.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p_sh.paragraph_format.first_line_indent = Pt(0)
            p_sh.paragraph_format.space_before = Pt(6)
            p_sh.paragraph_format.space_after = Pt(2)
            add_mixed_text_and_math(p_sh, subh_text, base_font_size=11.0, default_bold=True)
            i += 1
            continue

        # Subheadings Level 3 (Times New Roman 10pt Bold / Italic)
        if stripped.startswith("#### "):
            subh3_text = stripped[5:].strip()
            p_sh3 = doc.add_paragraph()
            p_sh3.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p_sh3.paragraph_format.first_line_indent = Pt(0)
            p_sh3.paragraph_format.space_before = Pt(4)
            p_sh3.paragraph_format.space_after = Pt(2)
            add_mixed_text_and_math(p_sh3, subh3_text, base_font_size=10.0, default_bold=True)
            i += 1
            continue

        # Callouts / alerts
        if stripped.startswith("> "):
            p_q = doc.add_paragraph()
            p_q.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p_q.paragraph_format.left_indent = Pt(10)
            p_q.paragraph_format.first_line_indent = Pt(0)
            p_q.paragraph_format.space_before = Pt(3)
            p_q.paragraph_format.space_after = Pt(3)
            callout_text = stripped[2:].replace("[!NOTE]", "").replace("[!WARNING]", "").replace("[!TIP]", "").replace("[!CAUTION]", "").strip()
            add_mixed_text_and_math(p_q, callout_text, base_font_size=9.5)
            i += 1
            continue

        # Images: ![caption](image_path)
        img_match = re.match(r"!\[(.*?)\]\((.*?)\)", stripped)
        if img_match:
            caption, img_rel_path = img_match.groups()
            img_abs_path = os.path.join(SCRIPT_DIR, img_rel_path.lstrip("/\\"))
            if os.path.exists(img_abs_path):
                is_wide_img = any(k in img_rel_path.lower() for k in ["fig2", "fig4", "trajectories", "vs"])
                if is_wide_img:
                    sec_img = doc.add_section(WD_SECTION_START.CONTINUOUS)
                    sec_img.top_margin = Pt(54)
                    sec_img.bottom_margin = Pt(54)
                    sec_img.left_margin = Pt(54)
                    sec_img.right_margin = Pt(54)
                    set_two_columns(sec_img, col_num=1)

                    p_img = doc.add_paragraph()
                    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_img.paragraph_format.space_before = Pt(8)
                    p_img.paragraph_format.space_after = Pt(2)
                    run_img = p_img.add_run()
                    run_img.add_picture(img_abs_path, width=Inches(6.6))

                    if caption:
                        p_cap = doc.add_paragraph()
                        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        p_cap.paragraph_format.space_before = Pt(0)
                        p_cap.paragraph_format.space_after = Pt(8)
                        r_cap = p_cap.add_run(caption)
                        r_cap.font.name = "Times New Roman"
                        r_cap.font.size = Pt(8.5)
                        r_cap.italic = True

                    sec_res = doc.add_section(WD_SECTION_START.CONTINUOUS)
                    sec_res.top_margin = Pt(54)
                    sec_res.bottom_margin = Pt(54)
                    sec_res.left_margin = Pt(54)
                    sec_res.right_margin = Pt(54)
                    set_two_columns(sec_res, col_num=2, col_space_dxa=360)
                else:
                    p_img = doc.add_paragraph()
                    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_img.paragraph_format.space_before = Pt(6)
                    p_img.paragraph_format.space_after = Pt(2)
                    run_img = p_img.add_run()
                    run_img.add_picture(img_abs_path, width=Inches(3.2))

                    if caption:
                        p_cap = doc.add_paragraph()
                        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        p_cap.paragraph_format.space_before = Pt(0)
                        p_cap.paragraph_format.space_after = Pt(6)
                        r_cap = p_cap.add_run(caption)
                        r_cap.font.name = "Times New Roman"
                        r_cap.font.size = Pt(8.5)
                        r_cap.italic = True
            i += 1
            continue

        # Bullet list
        if stripped.startswith("- ") or stripped.startswith("* "):
            p_b = doc.add_paragraph(style='List Bullet')
            p_b.paragraph_format.first_line_indent = Pt(0)
            p_b.paragraph_format.space_before = Pt(1)
            p_b.paragraph_format.space_after = Pt(1)
            add_mixed_text_and_math(p_b, stripped[2:], base_font_size=10.0)
            i += 1
            continue

        # Regular Body Paragraph: Justified, 12pt first line indent, 10pt Times New Roman, line spacing 1.05
        p_body = doc.add_paragraph()
        p_body.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_body.paragraph_format.first_line_indent = Pt(12)
        p_body.paragraph_format.space_before = Pt(0)
        p_body.paragraph_format.space_after = Pt(3)
        p_body.paragraph_format.line_spacing = 1.05
        add_mixed_text_and_math(p_body, stripped, base_font_size=10.0)
        i += 1

    if in_table and table_lines:
        render_paper_style_table(doc, table_lines)

    doc.save(docx_path)
    print(f"Generated Two-Column Paper DOCX: {docx_path}")

def convert_all():
    notes_dir = os.path.join(SCRIPT_DIR, "notes")
    for f in sorted(os.listdir(notes_dir)):
        if f.endswith(".md"):
            base = os.path.splitext(f)[0]
            md_file = os.path.join(notes_dir, f)
            docx_file = os.path.join(notes_dir, f"{base}.docx")
            compile_academic_note_docx(md_file, docx_file)

if __name__ == "__main__":
    convert_all()
