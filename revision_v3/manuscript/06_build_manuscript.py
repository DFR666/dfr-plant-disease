# -*- coding: utf-8 -*-
"""Build the revised manuscript (SIVP two-column format) from content.py."""
import os
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from docx import Document
from docx.shared import Pt, Cm, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

import content as C
import re

_CIT = re.compile(r"\[([0-9,\s\-–]+)\]")


def _expand(group):
    nums = set()
    for tok in group.split(","):
        tok = tok.strip()
        m = re.match(r"^(\d+)\s*[-–]\s*(\d+)$", tok)
        if m:
            nums.update(range(int(m.group(1)), int(m.group(2)) + 1))
        elif tok.isdigit():
            nums.add(int(tok))
    return nums


def renumber(body, refs):
    """Number references in order of first citation and reorder the list."""
    order = []
    for b in body:
        if b[0] in ("p", "h1", "h2"):
            for m in _CIT.finditer(b[1]):
                for n in sorted(_expand(m.group(1))):
                    if 1 <= n <= len(refs) and n not in order:
                        order.append(n)
    uncited = [i for i in range(1, len(refs) + 1) if i not in order]
    if uncited:
        print("WARNING: references never cited:", uncited)
        order += uncited
    mp = {old: new for new, old in enumerate(order, 1)}

    def repl(m):
        nums = sorted(mp[n] for n in _expand(m.group(1)) if n in mp)
        if not nums:
            return m.group(0)
        parts, i = [], 0
        while i < len(nums):
            j = i
            while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
                j += 1
            if j - i >= 2:
                parts.append(f"{nums[i]}–{nums[j]}")
            else:
                parts.extend(str(x) for x in nums[i:j + 1])
            i = j + 1
        return "[" + ", ".join(parts) + "]"

    new_body = [(b[0], _CIT.sub(repl, b[1])) if b[0] in ("p", "h1", "h2") else b
                for b in body]
    return new_body, [refs[old - 1] for old in order], mp

BASE = os.path.dirname(HERE)
FIG = os.path.join(BASE, "results", "figures")
OUT = os.path.join(HERE, "DFR_v3_manuscript.docx")
PDF = os.path.join(HERE, "DFR_v3_manuscript.pdf")

COL_W = Cm(7.7)


def set_cols(section, num, space=397):
    sectPr = section._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), str(num))
    cols.set(qn("w:space"), str(space))


def run_font(run, size=10, bold=False, italic=False, name="Times New Roman"):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def para(doc, text="", size=10, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
         before=0, after=3, line=1.0, first_indent=None, left_indent=None):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line
    if first_indent is not None:
        pf.first_line_indent = first_indent
    if left_indent is not None:
        pf.left_indent = left_indent
    if text:
        r = p.add_run(text)
        run_font(r, size, bold, italic)
    return p


def add_table(doc, spec):
    cap = para(doc, spec["caption"], size=9, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER,
               before=6, after=2, line=1.0)
    cap.paragraph_format.keep_with_next = True
    ncol = len(spec["header"])
    t = doc.add_table(rows=1 + len(spec["rows"]), cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    widths = [Cm(w) for w in spec["widths"]]
    for j, w in enumerate(widths):
        t.columns[j].width = w
    for i, row in enumerate([spec["header"]] + spec["rows"]):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.width = widths[j]
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            r = p.add_run(str(val))
            run_font(r, 7, bold=(i == 0))
    # tiny spacer after table
    para(doc, "", size=4, after=2)


def add_figure(doc, fname, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run()
    r.add_picture(os.path.join(FIG, fname), width=COL_W)
    para(doc, caption, size=9, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=6, line=1.0)


def main():
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(10)
    st.paragraph_format.space_after = Pt(0)

    sec1 = doc.sections[0]
    sec1.page_width, sec1.page_height = Cm(21.0), Cm(29.7)
    sec1.top_margin = sec1.bottom_margin = Cm(2.5)
    sec1.left_margin = sec1.right_margin = Cm(2.0)
    set_cols(sec1, 1)

    # ---- title block (single column) ----
    para(doc, C.TITLE, size=15, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
         before=0, after=8, line=1.0)
    para(doc, C.AUTHORS, size=11, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER,
         after=2, line=1.0)
    para(doc, C.AFFILIATION, size=9, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER,
         after=2, line=1.0)
    para(doc, C.CONTACT, size=9, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER,
         after=10, line=1.0)

    para(doc, "Abstract", size=9, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT,
         before=0, after=2, line=1.0)
    para(doc, C.ABSTRACT, size=9, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=6, line=1.0)
    para(doc, "Keywords: " + C.KEYWORDS, size=9, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
         after=6, line=1.0)

    # ---- body (two columns) ----
    sec2 = doc.add_section(WD_SECTION.CONTINUOUS)
    sec2.page_width, sec2.page_height = Cm(21.0), Cm(29.7)
    sec2.top_margin = sec2.bottom_margin = Cm(2.5)
    sec2.left_margin = sec2.right_margin = Cm(2.0)
    set_cols(sec2, 2)

    body, references, mapping = renumber(C.BODY, C.REFERENCES)
    print("renumbered refs, new order of old numbers:", [k for k, v in sorted(mapping.items(), key=lambda kv: kv[1])])

    for block in body:
        kind = block[0]
        if kind == "h1":
            p = para(doc, block[1], size=11, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT,
                     before=8, after=3, line=1.0)
            p.paragraph_format.keep_with_next = True
        elif kind == "h2":
            p = para(doc, block[1], size=10, bold=True, italic=True,
                     align=WD_ALIGN_PARAGRAPH.LEFT, before=6, after=2, line=1.0)
            p.paragraph_format.keep_with_next = True
        elif kind == "p":
            para(doc, block[1], size=10, after=3, line=1.0)
        elif kind == "fig":
            add_figure(doc, block[1], block[2])
        elif kind == "table":
            add_table(doc, C.TABLES[block[1]])
        elif kind == "refs":
            p = para(doc, block[1], size=10, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT,
                     before=8, after=3, line=1.0)
            p.paragraph_format.keep_with_next = True
            for i, ref in enumerate(references, 1):
                para(doc, f"{i}. {ref}", size=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                     after=1, line=1.0, left_indent=Cm(0.4))
                # hanging indent
                doc.paragraphs[-1].paragraph_format.first_line_indent = Cm(-0.4)

    doc.core_properties.title = C.TITLE
    doc.core_properties.author = C.AUTHORS
    doc.save(OUT)
    print("saved:", OUT)

    import win32com.client
    word = win32com.client.Dispatch("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    wd = word.Documents.Open(OUT)
    wd.SaveAs(PDF, FileFormat=17)
    print("pages:", wd.ComputeStatistics(2))
    wd.Close(False)
    word.Quit()


if __name__ == "__main__":
    main()
