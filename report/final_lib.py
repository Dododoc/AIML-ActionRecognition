"""Helpers for build_final_report.py (python-pptx on the course template)."""
import copy

from lxml import etree
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

FONT = "맑은 고딕"
BLUE = RGBColor(0x00, 0x6C, 0xB8)
DARK = RGBColor(0x1F, 0x2A, 0x37)
GRAY = RGBColor(0x4B, 0x55, 0x63)
LGRAY = RGBColor(0x8A, 0x94, 0xA3)
CARD = RGBColor(0xEE, 0xF4, 0xFA)
CARD2 = RGBColor(0xF5, 0xF7, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0xC8, 0x3E, 0x1E)
GREEN = RGBColor(0x1E, 0x8A, 0x55)
CLS_COL = {"Squat": RGBColor(0x00, 0x6C, 0xB8), "JumpSquat": RGBColor(0xE4, 0x57, 0x2E),
           "JumpingJack": RGBColor(0x29, 0xA3, 0x6A), "Lunge": RGBColor(0x8E, 0x5B, 0xB5)}

B = lambda t, **o: (t, {"bold": True, **o})                      # noqa: E731
Bl = lambda t, **o: (t, {"bold": True, "color": BLUE, **o})      # noqa: E731
R = lambda t, **o: (t, {"bold": True, "color": RED, **o})        # noqa: E731
N = lambda t, **o: (t, o)                                        # noqa: E731
G = lambda t, **o: (t, {"color": GRAY, **o})                     # noqa: E731


def set_font(run, size, color=DARK, bold=False, mono=False):
    run.font.size = Pt(size); run.font.bold = bold; run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rPr.set("lang", "ko-KR"); rPr.set("altLang", "en-US")
    for tag in ("a:latin", "a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rPr, qn(tag))
        el.set("typeface", "Consolas" if mono and tag == "a:latin" else FONT)


def _fill_paragraph(p, para, size, color, bold, mono=False):
    p._p.get_or_add_pPr().set("latinLnBrk", "0")
    for t, o in ([(para, {})] if isinstance(para, str) else [x if isinstance(x, tuple) else (x, {}) for x in para]):
        r = p.add_run(); r.text = t
        set_font(r, o.get("size", size), o.get("color", color), o.get("bold", bold), o.get("mono", mono))


def text(slide, x, y, w, h, paras, size=11, color=DARK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         line=1.08, space_after=3, bullet=False, mono=False, name=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True; tf.auto_size = None
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    tf.vertical_anchor = anchor
    for i, para in enumerate([paras] if isinstance(paras, str) else paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _fill_paragraph(p, para, size, color, bold, mono)
        if bullet:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Inches(0.17))); pPr.set("indent", str(-Inches(0.17)))
            bc = etree.SubElement(pPr, qn("a:buClr")); etree.SubElement(bc, qn("a:srgbClr"), val="006CB8")
            etree.SubElement(pPr, qn("a:buFont"), typeface="Arial")
            etree.SubElement(pPr, qn("a:buChar"), char="•")
            # schema order: lnSpc/spcBef/spcAft must come before bullet elements
        p.line_spacing = line
        p.space_after = Pt(space_after)
        pPr = p._p.get_or_add_pPr()
        for tag in ("a:buClr", "a:buFont", "a:buChar"):      # keep bullets after spacing elements
            el = pPr.find(qn(tag))
            if el is not None:
                pPr.remove(el); pPr.append(el)
    return tb


def box(slide, x, y, w, h, fill=CARD, radius=0.05, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    s.fill.solid(); s.fill.fore_color.rgb = fill
    s.line.fill.background(); s.shadow.inherit = False
    s.adjustments[0] = radius
    return s


def card(slide, x, y, w, h, title, paras, size=10.5, fill=CARD, title_color=BLUE, bullet=True, pad=0.14,
         line=1.08, space_after=3):
    box(slide, x, y, w, h, fill)
    ty = y + pad - 0.02
    if title:
        text(slide, x + pad, ty, w - 2 * pad, 0.28, [[(title, {"bold": True, "color": title_color, "size": size + 1.5})]])
        ty += 0.33
    text(slide, x + pad, ty, w - 2 * pad, h - (ty - y) - pad + 0.04, paras, size=size, bullet=bullet, line=line,
         space_after=space_after)


def chip(slide, x, y, label, fill, w=None, h=0.26, size=10):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                               Inches(w or 0.16 + 0.09 * len(label)), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = fill
    s.line.fill.background(); s.shadow.inherit = False
    s.adjustments[0] = 0.3
    tf = s.text_frame
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = label
    set_font(r, size, WHITE, True)
    return s


def node(slide, x, y, w, h, title, sub=None, fill=BLUE, color=WHITE, size=10.5, sub_size=9, sub_color=None):
    """A box of a flow diagram: bold title + small second line, centred."""
    s = box(slide, x, y, w, h, fill, radius=0.12)
    tf = s.text_frame
    tf.word_wrap = True
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(0.04))
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    _fill_paragraph(p, [(title, {"bold": True})], size, color, True)
    if sub:
        for line_ in sub.split("\n"):
            p = tf.add_paragraph(); p.alignment = PP_ALIGN.CENTER
            _fill_paragraph(p, line_, sub_size, sub_color or color, False)
    return s


def arrow(slide, x, y, w=0.26, h=0.2, color=LGRAY):
    s = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = color
    s.line.fill.background(); s.shadow.inherit = False
    return s


def pic(slide, path, x, y, w=None, h=None):
    return slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)


def table(slide, x, y, col_w, rows, row_h=0.3, size=10, header=True, head_fill=BLUE, first_col_bold=False,
          zebra=True, align=None):
    """rows: list of rows; a cell is str | (str, opts) | [runs] ; '\\n' in a str starts a new paragraph."""
    nr, nc = len(rows), len(rows[0])
    heights = row_h if isinstance(row_h, (list, tuple)) else [row_h] * nr
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(sum(col_w)), Inches(sum(heights)))
    t = gt.table
    tblPr = t._tbl.tblPr
    for attr in ("bandRow", "firstRow"):
        tblPr.set(attr, "0")
    st = tblPr.find(qn("a:tableStyleId"))
    if st is not None:
        st.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i in range(nr):
        t.rows[i].height = Inches(heights[i])
        for j in range(nc):
            cell = t.cell(i, j)
            v = rows[i][j]
            cell.text = ""
            cell.margin_left = Inches(0.07); cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03); cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            is_head = header and i == 0
            if isinstance(v, tuple):
                paras = [[v]]
            elif isinstance(v, list):
                paras = [v]
            else:
                paras = [[(s_, {})] for s_ in str(v).split("\n")]
            for k, para in enumerate(paras):
                p = cell.text_frame.paragraphs[0] if k == 0 else cell.text_frame.add_paragraph()
                if align and align[j] == "c":
                    p.alignment = PP_ALIGN.CENTER
                p.line_spacing = 1.03
                if is_head:
                    _fill_paragraph(p, [(r_[0], {**r_[1], "color": WHITE, "bold": True}) for r_ in
                                        [x_ if isinstance(x_, tuple) else (x_, {}) for x_ in para]], size, WHITE, True)
                else:
                    _fill_paragraph(p, para, size, BLUE if (first_col_bold and j == 0) else DARK,
                                    first_col_bold and j == 0)
            cell.fill.solid()
            cell.fill.fore_color.rgb = head_fill if is_head else (CARD2 if (zebra and i % 2 == 0) else WHITE)
            tcPr = cell._tc.get_or_add_tcPr()
            for k, ln in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):
                e = tcPr.find(qn(ln))
                if e is not None:
                    tcPr.remove(e)
                e = etree.Element(qn(ln), w="9525")
                sf = etree.SubElement(e, qn("a:solidFill")); etree.SubElement(sf, qn("a:srgbClr"), val="D5DEE8")
                tcPr.insert(k, e)
    return gt


def clone_header(prs, src):
    """New slide with the same layout and header (small label, section title, slide number) as src."""
    s = prs.slides.add_slide(src.slide_layout)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    for sh in src.shapes:
        if sh.name in ("TextBox 5", "TextBox 6") or sh.is_placeholder:
            s.shapes._spTree.append(copy.deepcopy(sh._element))
    return s


def reorder(prs, slides):
    lst = prs.slides._sldIdLst
    by_part = {prs.part.related_part(el.rId): el for el in lst}
    for el in list(lst):
        lst.remove(el)
    for s in slides:
        lst.append(by_part[s.part])


def headline(slide, runs, y=1.42, size=15.5):
    return text(slide, 0.5, y, 12.33, 0.4, [runs], size=size, bold=True, anchor=MSO_ANCHOR.MIDDLE)


def caption(slide, x, y, w, s, size=9, align=PP_ALIGN.LEFT):
    return text(slide, x, y, w, 0.22, [[(s, {"color": GRAY})]], size=size, align=align)
