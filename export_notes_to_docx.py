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
