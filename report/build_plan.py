"""
build_plan.py - fills Final_Project_Plan_Template.pptx (Assignment 4: final project plan, 1 slide).
Needs results/figures/plan_frame_*.png (scripts/a8_plan_frames.py) and results/*.json.
    python report/build_plan.py
"""
import os, json
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from lxml import etree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
TEMPLATE = os.path.join(ROOT, "..", "..", "Final_Project_Plan_Template.pptx")
OUT = os.path.join(HERE, "ProjectPlan_김건_20225650.pptx")

FONT = "맑은 고딕"
BLUE = RGBColor(0x00, 0x6C, 0xB8)
DARK = RGBColor(0x1F, 0x2A, 0x37)
GRAY = RGBColor(0x5B, 0x64, 0x72)
LGRAY = RGBColor(0x8A, 0x94, 0xA3)
CARD = RGBColor(0xEE, 0xF4, 0xFA)
CARD2 = RGBColor(0xF5, 0xF7, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CLS = ["Squat", "JumpSquat", "JumpingJack", "Lunge"]
CLS_COL = {"Squat": RGBColor(0x00, 0x6C, 0xB8), "JumpSquat": RGBColor(0xE4, 0x57, 0x2E),
           "JumpingJack": RGBColor(0x29, 0xA3, 0x6A), "Lunge": RGBColor(0x8E, 0x5B, 0xB5)}

P = json.load(open(os.path.join(RES, "problem_stats.json"), encoding="utf8"))
C = json.load(open(os.path.join(RES, "classification_check.json"), encoding="utf8"))
vids, clips = P["videos"], P["clips"]
N_VID, N_CLIP = len(vids), len(clips)
SECS = sum(v["kept"] / v["fps"] for v in vids)
PER = {c: sum(v["cls"] == c for v in vids) for c in CLS}


# ------------------------------------------------------------------ helpers (same style as build_report.py)
def set_font(run, size, color=DARK, bold=False):
    run.font.size = Pt(size); run.font.bold = bold; run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rPr.set("lang", "ko-KR"); rPr.set("altLang", "en-US")
    for tag in ("a:latin", "a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rPr, qn(tag))
        el.set("typeface", FONT)


def text(slide, x, y, w, h, paras, size=11, color=DARK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, line=1.0, space_after=0, name=None, bullet=False):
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
        pPr = p._p.get_or_add_pPr()
        pPr.set("latinLnBrk", "0")
        if bullet:                                   # real bullet with hanging indent
            pPr.set("marL", str(Inches(0.16))); pPr.set("indent", str(-Inches(0.16)))
            bc = etree.SubElement(pPr, qn("a:buClr")); etree.SubElement(bc, qn("a:srgbClr"), val="006CB8")
            etree.SubElement(pPr, qn("a:buFont"), typeface="Arial")
            etree.SubElement(pPr, qn("a:buChar"), char="•")
        p.line_spacing = line
        p.space_after = Pt(space_after)
        for t, o in ([(para, {})] if isinstance(para, str) else para):
            r = p.add_run(); r.text = t
            set_font(r, o.get("size", size), o.get("color", color), o.get("bold", bold))
    return tb


def box(slide, x, y, w, h, fill=CARD, radius=0.06, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    s.fill.solid(); s.fill.fore_color.rgb = fill
    s.line.fill.background(); s.shadow.inherit = False
    s.adjustments[0] = radius
    return s


def chip(slide, x, y, label, fill, w=None, h=0.24, size=9.5):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                               Inches(w or 0.13 + 0.085 * len(label)), Inches(h))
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


def section(slide, x, y, num, title, sub=None, w=7.0):
    runs = [(f"{num}  ", {"color": BLUE, "bold": True, "size": 13.5}), (title, {"color": BLUE, "bold": True, "size": 13.5})]
    if sub:
        runs.append(("   " + sub, {"color": LGRAY, "size": 9.5}))
    return text(slide, x, y, w, 0.3, [runs], anchor=MSO_ANCHOR.MIDDLE)


def table(slide, x, y, w, rows, col_w, row_h=0.27, size=9.5):
    nr, nc = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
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
        t.rows[i].height = Inches(row_h)
        for j in range(nc):
            cell = t.cell(i, j)
            val, opts = rows[i][j] if isinstance(rows[i][j], tuple) else (rows[i][j], {})
            cell.text = ""
            cell.margin_left = Inches(0.07); cell.margin_right = Inches(0.05)
            cell.margin_top = Inches(0.01); cell.margin_bottom = Inches(0.01)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p._p.get_or_add_pPr().set("latinLnBrk", "0")
            r = p.add_run(); r.text = str(val)
            if i == 0:
                set_font(r, size, WHITE, True)
                cell.fill.solid(); cell.fill.fore_color.rgb = BLUE
            else:
                set_font(r, opts.get("size", size), opts.get("color", DARK), opts.get("bold", False))
                cell.fill.solid(); cell.fill.fore_color.rgb = CARD2 if i % 2 == 0 else WHITE
            tcPr = cell._tc.get_or_add_tcPr()
            for k, ln in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):
                e = tcPr.find(qn(ln))
                if e is not None:
                    tcPr.remove(e)
                e = etree.Element(qn(ln), w="9525")
                sf = etree.SubElement(e, qn("a:solidFill")); etree.SubElement(sf, qn("a:srgbClr"), val="D5DEE8")
                tcPr.insert(k, e)
    return gt


def delete_slide(prs, slide):
    sldIdLst = prs.slides._sldIdLst
    for sldId in list(sldIdLst):
        if prs.part.related_part(sldId.rId) is slide.part:
            prs.part.drop_rel(sldId.rId)
            sldIdLst.remove(sldId)


B = lambda t, **o: (t, {"bold": True, **o})
Bl = lambda t, **o: (t, {"bold": True, "color": BLUE, **o})
N = lambda t, **o: (t, o)

# ================================================================== build
prs = Presentation(TEMPLATE)
s_cover, s_plan, s_blank, s_end = prs.slides
delete_slide(prs, s_blank)                      # submission is 1 content slide

# ------------------------------------------------------------------ cover
for sh in s_cover.shapes:
    if sh.has_text_frame and sh.text_frame.text.startswith("Human Action"):
        sh.width = Inches(12.2)                  # one line, no mid-word break
        for p in sh.text_frame.paragraphs:
            p._p.get_or_add_pPr().set("latinLnBrk", "0")
    if sh.has_text_frame and sh.text_frame.text.strip() == "Final Project":
        r = sh.text_frame.paragraphs[0].runs
        r[0].text = "Assignment 04  ·  Final Project"
        for x in r[1:]:
            x._r.getparent().remove(x._r)
        sh.width = Inches(6)
text(s_cover, 0.74, 4.42, 9.5, 0.4, [[N("Squat · JumpSquat · JumpingJack · Lunge", color=WHITE, size=16)]])
text(s_cover, 0.74, 4.86, 9.5, 0.35, [[N("김건 · 20225650", color=RGBColor(0xCF, 0xE3, 0xF5), size=13, bold=True)]])

# ------------------------------------------------------------------ plan slide
for sh in list(s_plan.shapes):                   # drop the instruction text
    if sh.has_text_frame and sh.name in ("TextBox 33", "TextBox 34", "TextBox 35") or \
            (sh.has_text_frame and "Optional" in sh.text_frame.text):
        sh._element.getparent().remove(sh._element)

text(s_plan, 0.45, 1.27, 12.43, 0.36,
     [[N("운동 4가지를 MediaPipe 3D 관절로 분류 — "), Bl("학습은 YouTube 영상"), N(", "),
       Bl("테스트는 직접 촬영한 영상"), N("으로 사람 · 장소 · 촬영 세션을 완전히 분리")]],
     size=12.5, anchor=MSO_ANCHOR.MIDDLE)

LX, LW = 0.45, 7.45
# 01 classes
section(s_plan, LX, 1.75, "01", "Action Classes", "무엇을 · 왜 분류하나")
rows = [["클래스", "정의 (사람이 보고 구분하는 기준)", "핵심 단서"],
        [("Squat", {"color": CLS_COL["Squat"], "bold": True}), "엉덩이를 무릎 높이까지 내렸다 올라옴, 발은 바닥에", "골반 높이"],
        [("JumpSquat", {"color": CLS_COL["JumpSquat"], "bold": True}), "스쿼트로 앉았다가 점프 — 매 회 두 발이 바닥에서 뜸", "발이 뜨는지"],
        [("JumpingJack", {"color": CLS_COL["JumpingJack"], "bold": True}), "점프하며 팔은 머리 위로, 다리는 옆으로 벌렸다 모음", "팔 · 다리 벌림"],
        [("Lunge", {"color": CLS_COL["Lunge"], "bold": True}), "한 발을 앞으로 내딛고 양 무릎을 굽힘 (좌우 비대칭)", "앞뒤 다리 차이"]]
table(s_plan, LX, 2.07, LW, rows, [1.3, 4.6, 1.55], row_h=0.27, size=9.8)
box(s_plan, LX, 3.47, LW, 0.66, name="WhyCard")
text(s_plan, LX + 0.13, 3.5, LW - 0.25, 0.6, [
    [B("왜? ", color=BLUE), N("카메라 1대로 홈트레이닝 운동을 자동 기록 · 횟수 세기 (센서 없이)")],
    [B("Squat ↔ JumpSquat", color=BLUE), N("은 자세가 같고 "), B("발이 뜨는지만"),
     N(" 다른 어려운 쌍 → 과제 3에서 복원한 점프 정보가 분류에 실제로 쓸모 있는지 검증")]],
    size=10, line=1.08, space_after=1, anchor=MSO_ANCHOR.MIDDLE)

# 02 data collection
section(s_plan, LX, 4.25, "02", "Data Collection", "학습 데이터: YouTube 운동 영상")
per = " · ".join(f"{PER[c]}" for c in CLS)
text(s_plan, LX, 4.58, LW, 1.0, [
    [B(f"클래스당 {min(PER.values())}–{max(PER.values())}개, 총 {N_VID}개 영상 수집 완료"),
     N(f" ({per}개, 최소 5개 기준 초과) → {N_CLIP}개 클립 · {SECS:.0f}초")],
    [N("영상마다 "), B("사람(남 · 여) · 배경 · 카메라 각도(정면 · 측면 · 사선)"), N("가 다르게 골라 다양성 확보")],
    [N("선별 기준: 1명 · 전신이 보이는 영상만 → 분할 화면 · 2인 · 혼잡한 헬스장 영상 3개 제외")],
    [N("MediaPipe 3D 33관절 → 과제 3 후처리 → 30프레임 창. GitHub에는 영상 대신 "), B("키포인트만"), N(" 업로드")]],
    size=10, line=1.05, space_after=2.5, bullet=True)

# 03 test data
section(s_plan, LX, 5.75, "03", "Test Data", "학습 데이터와 독립")
text(s_plan, LX, 6.08, LW, 1.1, [
    [B("본인 + 친구 1–2명을 스마트폰으로 직접 촬영"), N(" → 학습 영상에 없는 "), Bl("사람 · 장소 · 촬영 세션")],
    [N("클래스마다 2개 이상 (정면 1 + 측면/사선 1), 전신 · 30 fps — "), B("데모 영상"), N("(오답 장면 포함)에도 사용")],
    [N("학습 · 하이퍼파라미터 선택에는 쓰지 않음 → 모델 선택은 학습 데이터 안의 "), B("영상 단위 5-fold 교차검증")],
    [N("창을 자르기 "), B("전에"), N(" 영상 단위로 분리 → 같은 영상의 창이 학습 · 평가에 함께 들어가지 않음 (누수 방지)")]],
    size=10, line=1.05, space_after=2.5, bullet=True)

# 04 example frames
RX, RW = 8.15, 4.73
section(s_plan, RX, 1.75, "04", "Example Frames", "학습 영상 + MediaPipe 관절", w=RW)
tw, gap = (RW - 0.1) / 2, 0.1
th = tw * 3 / 4
for k, c in enumerate(CLS):
    x = RX + (k % 2) * (tw + gap); y = 2.07 + (k // 2) * (th + gap)
    s_plan.shapes.add_picture(os.path.join(FIG, f"plan_frame_{c}.png"), Inches(x), Inches(y), Inches(tw), Inches(th))
    chip(s_plan, x + 0.07, y + th - 0.31, c, CLS_COL[c])

# progress strip
ys = 2.07 + 2 * th + gap + 0.14
box(s_plan, RX, ys, RW, 7.12 - ys, name="StatusCard")
r = C["Ours"]
text(s_plan, RX + 0.14, ys + 0.06, RW - 0.26, 7.12 - ys - 0.12, [
    [B("진행 상황", color=BLUE)],
    [B("✓ W13 "), N("데이터 수집 · 후처리 완료 (과제 3)")],
    [B("✓ W14 "), N(f"기본 MLP {r['acc_mean']:.1f} ± {r['acc_std']:.1f}% (영상 단위 교차검증)")],
    [B("→ W15 "), N("점프 · 높이 정보를 쓰는 모델 실험, 테스트 촬영, 보고서 · 데모")]],
    size=9.8, line=1.05, space_after=2, anchor=MSO_ANCHOR.MIDDLE)

prs.save(OUT)
print("saved", OUT)
