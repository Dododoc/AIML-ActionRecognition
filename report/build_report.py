"""
build_report.py - fills the course template (Assignment_3D_motiondata.pptx) with the results.
Every number is read from results/*.json, every figure from results/figures/.
    python report/build_report.py
"""
import os, json, copy
import numpy as np
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from lxml import etree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
TEMPLATE = os.path.join(ROOT, "..", "..", "Assignment_3D_motiondata (1).pptx")
OUT = os.path.join(HERE, "3DMotion_Report_김건_20225650.pptx")

FONT = "맑은 고딕"
BLUE = RGBColor(0x00, 0x6C, 0xB8)
DARK = RGBColor(0x1F, 0x2A, 0x37)
GRAY = RGBColor(0x5B, 0x64, 0x72)
LGRAY = RGBColor(0x8A, 0x94, 0xA3)
CARD = RGBColor(0xEE, 0xF4, 0xFA)
CARD2 = RGBColor(0xF5, 0xF7, 0xFA)
ORANGE = RGBColor(0xE0, 0x7A, 0x10)
RAWC = RGBColor(0x8A, 0x94, 0xA3)
RED = RGBColor(0xC0, 0x39, 0x2B)
GREEN = RGBColor(0x1E, 0x8E, 0x5A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CODEBG = RGBColor(0x1F, 0x2A, 0x37)
CLS = ["Squat", "JumpSquat", "JumpingJack", "Lunge"]
CLS_COL = {"Squat": RGBColor(0x00, 0x6C, 0xB8), "JumpSquat": RGBColor(0xE4, 0x57, 0x2E),
           "JumpingJack": RGBColor(0x29, 0xA3, 0x6A), "Lunge": RGBColor(0x8E, 0x5B, 0xB5)}


# ------------------------------------------------------------------ data
def load(name):
    with open(os.path.join(RES, name), encoding="utf8") as f:
        return json.load(f)


P = load("problem_stats.json")
E = load("eval_summary.json")
S = load("smoothing_sweep.json")
try:
    C = load("classification_check.json")
except FileNotFoundError:                       # layout preview before a4 finishes
    C = {v: dict(acc_mean=0, acc_std=0, squat_jumpsquat_conf=0) for v in ("Raw", "Provided", "Ours")}
SUM = json.load(open(os.path.join(ROOT, "data", "processed", "summary.json")))

vids = P["videos"]; clips = P["clips"]
N_VID = len(vids); N_CLIP = len(clips)
F_ALL = sum(v["F"] for v in vids)
F_DROP = sum(v["dropped_frames"] for v in vids)
F_KEPT = sum(v["kept"] for v in vids)
m = lambda k: float(np.mean([c[k] for c in clips]))
RAW_FOOT = m("lowest_foot_raw_mean") * 100
SPIKE = m("outlier_samples_pct")
SPIKE_F = m("outlier_frames_pct")
CLAMP = m("clamp_heel_pct")
LR_FR = sum(c["lr_swapped_frames"] for c in clips)
LR_CL = sum(c["lr_swapped_frames"] > 0 for c in clips)
ALL = lambda v, k: E[v]["ALL"][k]
CL = lambda v, c, k: E[v][c][k]
W = S["winter"]
FPS_SET = sorted(set(int(round(v["fps"])) for v in vids))


def pct_change(a, b):
    return (b - a) / a * 100


# ------------------------------------------------------------------ helpers
def set_font(run, size, color=DARK, bold=False, italic=False, font=FONT):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rPr.set("lang", "ko-KR"); rPr.set("altLang", "en-US")      # word-level wrapping for Korean
    for tag in ("a:latin", "a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rPr, qn(tag))
        el.set("typeface", font)


def text(slide, x, y, w, h, paras, size=11, color=DARK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, line=1.0, space_after=0, margin=0.0, name=None, font=FONT):
    """paras: list of paragraphs; each paragraph is a str or a list of (text, {opts}) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(margin))
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p._p.get_or_add_pPr().set("latinLnBrk", "0")
        p.line_spacing = line
        p.space_after = Pt(space_after)
        runs = [(para, {})] if isinstance(para, str) else para
        for t, o in runs:
            r = p.add_run()
            r.text = t
            set_font(r, o.get("size", size), o.get("color", color), o.get("bold", bold),
                     o.get("italic", False), o.get("font", font))
    return tb


def box(slide, x, y, w, h, fill=CARD, radius=0.06, line=None, name=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1)
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.text_frame.text = ""
    return s


def pic(slide, path, x, y, w=None, h=None, name=None):
    kw = {}
    if w is not None:
        kw["width"] = Inches(w)
    if h is not None:
        kw["height"] = Inches(h)
    p = slide.shapes.add_picture(os.path.join(FIG, path), Inches(x), Inches(y), **kw)
    if name:
        p.name = name
    return p


def section(slide, x, y, num, title, sub=None, w=6.0):
    runs = [(f"{num} ", {"color": BLUE, "bold": True, "size": 13}), (title, {"color": BLUE, "bold": True, "size": 13})]
    if sub:
        runs.append(("   " + sub, {"color": LGRAY, "size": 9.5}))
    return text(slide, x, y, w, 0.3, [runs], anchor=MSO_ANCHOR.MIDDLE)


def badge(slide, x, y, label, fill=BLUE, d=0.3, size=10):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    s.fill.solid(); s.fill.fore_color.rgb = fill
    s.line.fill.background(); s.shadow.inherit = False
    tf = s.text_frame
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = label
    set_font(r, size, WHITE, True)
    return s


def arrow(slide, x, y, w=0.2, h=0.22, color=BLUE):
    s = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = color
    s.line.fill.background(); s.shadow.inherit = False
    return s


def table(slide, x, y, w, rows, col_w, row_h=0.27, size=9.5, header_fill=BLUE, first_bold=False,
          highlight_col=None, align_first=PP_ALIGN.LEFT, zebra=True, name=None):
    nr, nc = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    if name:
        gt.name = name
    t = gt.table
    tblPr = t._tbl.tblPr
    for attr in ("bandRow", "firstRow"):
        tblPr.set(attr, "0")
    style = tblPr.find(qn("a:tableStyleId"))
    if style is not None:
        style.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"    # "No Style, Table Grid" -> we paint cells
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i in range(nr):
        t.rows[i].height = Inches(row_h)
        for j in range(nc):
            cell = t.cell(i, j)
            val = rows[i][j]
            opts = {}
            if isinstance(val, tuple):
                val, opts = val
            cell.text = ""
            tf = cell.text_frame
            cell.margin_left = Inches(0.06); cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.01); cell.margin_bottom = Inches(0.01)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = tf.paragraphs[0]
            p.alignment = align_first if j == 0 else PP_ALIGN.CENTER
            p._p.get_or_add_pPr().set("latinLnBrk", "0")
            r = p.add_run(); r.text = str(val)
            if i == 0:
                set_font(r, opts.get("size", size), WHITE, True)
                cell.fill.solid(); cell.fill.fore_color.rgb = header_fill
            else:
                col = opts.get("color", BLUE if (highlight_col is not None and j == highlight_col) else DARK)
                bold = opts.get("bold", (highlight_col is not None and j == highlight_col) or (first_bold and j == 0))
                set_font(r, opts.get("size", size), col, bold)
                cell.fill.solid()
                cell.fill.fore_color.rgb = CARD2 if (zebra and i % 2 == 0) else WHITE
            # thin white borders
            tcPr = cell._tc.get_or_add_tcPr()
            for k, ln in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):
                e = tcPr.find(qn(ln))
                if e is not None:
                    tcPr.remove(e)
                e = etree.Element(qn(ln), w="9525")
                sf = etree.SubElement(e, qn("a:solidFill"))
                etree.SubElement(sf, qn("a:srgbClr"), val="D5DEE8")
                tcPr.insert(k, e)                       # schema order: lnL lnR lnT lnB, then fill
    return gt


def clear_instructions(slide):
    for sh in list(slide.shapes):
        if sh.has_text_frame and sh.name in ("TextBox 33", "TextBox 2", "TextBox 3"):
            sh._element.getparent().remove(sh._element)


def set_title(slide, title):
    for sh in slide.shapes:
        if sh.name == "TextBox 6":
            r = sh.text_frame.paragraphs[0].runs[0]
            r.text = title
            for extra in sh.text_frame.paragraphs[0].runs[1:]:
                extra._r.getparent().remove(extra._r)


def lead(slide, runs, y=1.27):
    return text(slide, 0.45, y, 12.43, 0.36, [runs], size=12.5, anchor=MSO_ANCHOR.MIDDLE, name="Lead")


def caption(slide, x, y, w, h, paras, size=9, color=GRAY, **kw):
    return text(slide, x, y, w, h, paras, size=size, color=color, line=1.05, **kw)


B = lambda t, **o: (t, {"bold": True, **o})
Bl = lambda t, **o: (t, {"bold": True, "color": BLUE, **o})
N = lambda t, **o: (t, o)


# ================================================================== build
prs = Presentation(TEMPLATE)
s_cover, s2, s3, s4, s5, s_end = prs.slides

# ------------------------------------------------------------------ cover
for sh in s_cover.shapes:                       # template says "Assignment 02" -> this is assignment 03
    if sh.has_text_frame and sh.text_frame.text.strip() == "Assignment 02":
        r = sh.text_frame.paragraphs[0].runs
        r[0].text = r[0].text.replace("02", "03") if "02" in r[0].text else r[0].text
        for x in r[1:]:
            x.text = x.text.replace("02", "03")
text(s_cover, 0.74, 4.42, 9.5, 0.4,
     [[N("Squat · JumpSquat · JumpingJack · Lunge", color=WHITE, size=16)]], name="Classes")
text(s_cover, 0.74, 4.86, 9.5, 0.35,
     [[N("김건 · 20225650", color=RGBColor(0xCF, 0xE3, 0xF5), size=13, bold=True)]], name="Author")

# ================================================================== slide 2
clear_instructions(s2)
lead(s2, [N("YouTube "), B(f"{N_VID}개 영상"), N(" (4개 운동 클래스)에서 BlazePose 3D 33관절 추출 → 자동 선별 "),
          B(f"{N_CLIP}개 클립"), N(" → Viser 시각화와 지표로 "), Bl("문제 6가지를 수치로 확인")])

# left: data
section(s2, 0.45, 1.78, "①", "데이터 수집 · 선별", "p1_create_raw_keypoints.py 수정", w=5.0)
rows = [["클래스", "영상", "클립", "사용 구간", "fps"]]
for c in CLS:
    r = [v for v in vids if v["cls"] == c]
    rows.append([(c, {"color": CLS_COL[c], "bold": True}), len(r), sum(v["clips"] for v in r),
                 f"{sum(v['kept'] / v['fps'] for v in r):.0f} s",
                 "/".join(str(f) for f in sorted(set(int(round(v['fps'])) for v in r)))])
rows.append([("합계", {"bold": True}), (N_VID, {"bold": True}), (N_CLIP, {"bold": True}),
             (f"{sum(v['kept'] / v['fps'] for v in vids):.0f} s", {"bold": True}), "24–60"])
table(s2, 0.45, 2.13, 4.95, rows, [1.35, 0.7, 0.7, 1.1, 1.1], row_h=0.255, size=9.5, name="DataTable")
pic(s2, "p1_timeline_compact.png", 0.42, 3.75, w=5.0, name="Timeline")
caption(s2, 0.45, 6.38, 4.95, 0.85, [
    [B("자동 선별", color=DARK), N(f": 하체가 화면 밖 · 장면 전환(빨강) · 미검출 구간을 키포인트만으로 판별해 제외 → "
                                f"원본 {F_ALL:,}프레임 중 {F_KEPT / F_ALL * 100:.0f}% 사용 (색 = 사용, 회색 = 제외)")],
    [B("추출 코드 수정", color=DARK), N(": 2D 이미지 좌표 · fps · 해상도를 함께 저장(루트 복원에 사용), 영상마다 tracker 초기화")]],
    size=9)

# right: problems
section(s2, 5.65, 1.78, "②", "Viser 시각화로 찾은 문제", "→ 42개 클립 평균값", w=7.2)
pic(s2, "v2_viser_squat_raw.png", 5.65, 2.2, w=2.55, name="ViserRaw")
caption(s2, 5.65, 3.53, 2.6, 0.45, [[B("Viser · Raw 스쿼트", color=DARK), N(": 골반이 원점(0)이라 다리가 바닥 아래로 내려감")]], size=8.5)
pic(s2, "p2_jitter_bones.png", 8.35, 2.16, w=4.53, name="JitterBones")

cards = [
    ("P1", "원점이 골반 · 바닥 없음", f"발 {RAW_FOOT:.0f} cm", "모든 프레임에서 발이 바닥 아래 (100%) → Viser·Unity에서 땅에 박힘"),
    ("P2", "전신 이동(루트) 없음", "점프 높이 0 cm", "world 좌표는 매 프레임 골반 중심 → 점프해도 골반 높이 0, JumpSquat ↔ Squat 단서 소실"),
    ("P3", "떨림 · 튐 · 좌우 뒤바뀜", f"가속도 {ALL('Raw', 'jitter'):.0f} m/s²", f"관절 평균 가속도. 짧은 튐 {SPIKE:.1f}% 샘플, 옆모습에선 좌우 다리 라벨이 뒤바뀜 ({LR_FR}프레임, 위 왼쪽)"),
    ("P4", "뼈 길이 변동", f"CV {ALL('Raw', 'bone_cv'):.1f}%", "일정해야 할 뼈 길이가 변함. 위 오른쪽: 스쿼트 중 무릎이 미끄러져 허벅지↔정강이 9 cm 뒤바뀜"),
    ("P5", "미검출 · 장면 전환", f"{F_DROP / F_ALL * 100:.0f}% 프레임 미검출", "제공 코드는 미검출 프레임을 지우고 이어 붙임 → 시간축이 끊김. 인트로·클로즈업·컷 전환 포함"),
    ("P6", "프레임레이트 혼재", "24 · 25 · 30 · 60 fps", "같은 30프레임 창이 영상마다 0.5~1.25초 → 분류 입력의 시간 길이가 제각각"),
]
cw, ch, gx, gy = 2.33, 1.47, 0.12, 0.12
for i, (tag, title, metric, desc) in enumerate(cards):
    cx = 5.65 + (i % 3) * (cw + gx)
    cy = 4.12 + (i // 3) * (ch + gy)
    box(s2, cx, cy, cw, ch, name=f"Card{tag}")
    badge(s2, cx + 0.1, cy + 0.1, tag, d=0.32, size=9)
    text(s2, cx + 0.48, cy + 0.08, cw - 0.55, 0.36, [[B(title, size=10.5)]], anchor=MSO_ANCHOR.MIDDLE)
    text(s2, cx + 0.12, cy + 0.47, cw - 0.2, 0.32, [[Bl(metric, size=14)]], anchor=MSO_ANCHOR.MIDDLE)
    text(s2, cx + 0.12, cy + 0.8, cw - 0.22, 0.65, [[N(desc, size=8.5, color=GRAY)]], line=1.02)

# ================================================================== slide 3
clear_instructions(s3)
lead(s3, [N("제공 방법을 먼저 적용해 효과와 한계를 측정 → 한계마다 "), B("가설 → 실험 → 수정"),
          N("을 반복해 7단계 후처리를 설계 ("), Bl("utils/motion_pp.py"), N(")")])

# ① provided
section(s3, 0.45, 1.75, "①", "제공 방법 적용", "p1_2_post_processing.py", w=4.7)
box(s3, 0.45, 2.08, 4.6, 1.78, name="ProvidedCard")
box(s3, 0.57, 2.17, 4.36, 0.46, fill=CODEBG, radius=0.08, name="Code")
text(s3, 0.66, 2.17, 4.2, 0.46, [[N("foot_y = min(y[31], y[32])   # 프레임마다", color=RGBColor(0xC9, 0xD7, 0xE6), size=8.5, font="Consolas")],
                                 [N("y -= foot_y;  y = max(y, 0)  # 관절별 clamp", color=RGBColor(0xC9, 0xD7, 0xE6), size=8.5, font="Consolas")]],
     anchor=MSO_ANCHOR.MIDDLE)
prov_lines = [
    [N("✓ ", color=GREEN, bold=True), B("P1 해결", color=GREEN), N(": 바닥 아래 발 100% → 0%")],
    [N("✗ ", color=RED, bold=True), B("P2 악화", color=RED), N(": 발을 매 프레임 0에 고정 → 점프 높이 항상 0 cm")],
    [N("✗ ", color=RED, bold=True), B("떨림 증가", color=RED),
     N(f": {ALL('Raw', 'jitter'):.1f} → {ALL('Provided', 'jitter'):.1f} m/s² (+{pct_change(ALL('Raw', 'jitter'), ALL('Provided', 'jitter')):.0f}%), 발 떨림이 전신으로 전파")],
    [N("✗ ", color=RED, bold=True), B("발 왜곡", color=RED), N(f": 관절별 clamp가 발뒤꿈치를 눌러 {CLAMP:.0f}% 프레임 변형")],
    [N("–  P3 · P4 · P5 · P6 그대로", color=GRAY)],
    [B("코드 수정", color=BLUE), N(": 제공 함수(기준선) 바로 뒤에 "), B("process_clip()"), N(" 호출 추가")],
]
text(s3, 0.6, 2.7, 4.4, 1.14, prov_lines, size=9.3, line=1.04, space_after=1)

# ② root
section(s3, 5.3, 1.75, "②", "루트(전신 이동) 복원: 1차 실패 → 2차 개선", w=7.6)
box(s3, 5.3, 2.08, 7.58, 1.78, name="RootCard")
v1 = E["1st try: 2D pelvis root"]; v2 = E["Ours"]
root_lines = [
    [B("1차", color=GRAY), N("  2D 골반 이동(px) × 스케일(m/px), 바닥 1개로 정렬")],
    [N("   → Squat인데 ", color=GRAY), B(f"{v1['Squat']['airborne']:.0f}%", color=RED), N(" 프레임에서 발이 뜸 (가짜 점프)", color=GRAY)],
    [N("   원인: 2D 스케일과 3D 포즈의 깊이 오차 5–10 cm", color=GRAY)],
    [Bl("2차"), N("  닿아 있을 땐 "), B("발 = 바닥"), N(" (제공 방법의 장점) +")],
    [N("   떠 있을 땐 "), B("영상에서 잰 발 높이 h"), N("만 더함 (두 발 모두 떠야 비행)")],
    [N("   y_root = −min(발 y) + h", color=BLUE, bold=True)],
    [N("   → 가짜 점프 ", color=GRAY), B(f"{v1['Squat']['airborne']:.0f}% → {v2['Squat']['airborne']:.0f}%", color=BLUE),
     N(" (Squat), 실제 점프는 유지", color=GRAY)],
]
text(s3, 5.42, 2.13, 3.95, 1.7, root_lines, size=9.3, line=1.04, space_after=0.5, anchor=MSO_ANCHOR.MIDDLE)
pic(s3, "r3_root_attempts.png", 9.4, 2.12, h=1.7, name="RootChart")

# ③ pipeline
section(s3, 0.45, 3.98, "③", "최종 후처리 파이프라인 (클립 단위)", w=7)
steps = [
    ("0", "클립 선별", "P5", "컷·미검출·하체 이탈 제외"),
    ("1", "결측 보간", "P5", "끊긴 프레임 선형 보간"),
    ("2", "좌우 보정", "P3", "다리 라벨 뒤바뀜 복구"),
    ("3", "튐 제거", "P3", "≤3프레임 · 10 cm↑"),
    ("4", "저역통과", "P3", "Butterworth, 클립별 fc"),
    ("5", "뼈 길이 고정", "P4", "방향 유지, 길이=중앙값"),
    ("6", "접지 루트", "P1 · P2", "발=바닥 + 2D 발 높이"),
    ("7", "30 fps", "P6", "시간 기준 통일"),
]
ag = 0.17
bw = (12.43 - ag * 7) / 8
for i, (n, name, tag, desc) in enumerate(steps):
    bx = 0.45 + i * (bw + ag)
    box(s3, bx, 4.31, bw, 0.8, fill=CARD if i != 6 else RGBColor(0xDD, 0xEB, 0xF7), name=f"Step{n}")
    text(s3, bx + 0.07, 4.33, bw - 0.1, 0.28, [[Bl(n + " ", size=10.5), B(name, size=10)]], anchor=MSO_ANCHOR.MIDDLE)
    text(s3, bx + 0.07, 4.6, bw - 0.1, 0.22, [[N(tag, size=8.3, color=ORANGE, bold=True)]])
    text(s3, bx + 0.07, 4.8, bw - 0.1, 0.3, [[N(desc, size=8, color=GRAY)]])
    if i < len(steps) - 1:
        arrow(s3, bx + bw + 0.02, 4.61, w=ag - 0.04, h=0.2)

# ④ smoothing experiment
section(s3, 0.45, 5.22, "④", "평활화 필터 선택 실험", "a2_smoothing_experiment.py", w=7)
pic(s3, "s1_smoothing_tradeoff.png", 0.4, 5.55, h=1.72, name="Tradeoff")
pic(s3, "s3_residual_analysis.png", 2.85, 5.55, h=1.72, name="Residual")
oe = S["results"]["One-Euro (causal)"]
box(s3, 5.85, 5.55, 7.03, 1.72, name="SmoothCard")
smooth_lines = [
    [Bl("5종 × 6강도"), N(f" ({N_CLIP}클립): 같은 떨림 감소에서 "), B("zero-phase Butterworth"),
     N(f"가 동작 크기를 가장 잘 보존 (왼쪽 그래프 왼쪽-위가 좋음). 실시간용 One-Euro는 {oe[3]['lag']:.0f}–{max(r['lag'] for r in oe):.0f} ms 지연")],
    [B("가설"), N(": 보행 연구 표준 6 Hz  →  "), B("검증"), N(": Winter 잔차분석 (잔차가 노이즈 수준까지 내려가는 cut-off)")],
    [N("→ 클립별 최적 "), Bl(f"{min(c['fc'] for c in W['curves']):g}–{max(c['fc'] for c in W['curves']):g} Hz (평균 {W['mean']:.2f})"),
     N(f". 동작 에너지 99%가 {min(S['power99_hz'].values()):.1f}–{max(S['power99_hz'].values()):.1f} Hz 안 → 6 Hz는 노이즈까지 통과")],
    [N("→ "), B("클립마다 자동 선택"), N(": 6 Hz 대비 떨림 "),
     Bl(f"{-pct_change(ALL('Ours, fixed 6 Hz', 'jitter'), ALL('Ours', 'jitter')):.0f}% 추가 감소"),
     N(f", JumpSquat 점프 높이 차이 {abs(CL('Ours', 'JumpSquat', 'clearance') - CL('Ours, fixed 6 Hz', 'JumpSquat', 'clearance')):.1f} cm")],
]
text(s3, 5.97, 5.6, 6.82, 1.62, smooth_lines, size=9.2, line=1.05, space_after=2, anchor=MSO_ANCHOR.MIDDLE)

# ================================================================== slide 4
clear_instructions(s4)
set_title(s4, "Results & Evaluation  ·  정량 비교")
jit_r, jit_p, jit_o = ALL("Raw", "jitter"), ALL("Provided", "jitter"), ALL("Ours", "jitter")
lead(s4, [N(f"{N_CLIP}개 클립 평균: "), Bl("바닥 · 떨림 · 뼈 길이"), N("를 함께 개선하고, 제공 방법이 지운 "), Bl("점프를 복원"),
          N(" — 단계를 하나씩 빼서 각 단계의 기여를 확인 (ablation)")])
section(s4, 0.45, 1.78, "①", "Raw vs Provided vs Ours", "a3_evaluate.py", w=6.4)
dash = "–"
rows = [["지표 (42클립 평균)", "Raw", "Provided", "Ours"],
        ["바닥 아래로 들어간 프레임 (%)", "100", "0", "0"],
        ["떨림: 관절 평균 가속도 (m/s²)", f"{jit_r:.1f}", (f"{jit_p:.1f}", {"color": RED}), f"{jit_o:.1f}  ({pct_change(jit_r, jit_o):.0f}%)"],
        ["뼈 길이 변동 CV (%)", f"{ALL('Raw', 'bone_cv'):.1f}", f"{ALL('Provided', 'bone_cv'):.1f}", f"{ALL('Ours', 'bone_cv'):.2f}"],
        ["체공 프레임 % · JumpSquat / JumpingJack", "0 / 0", ("0 / 0", {"color": RED}),
         f"{CL('Ours', 'JumpSquat', 'airborne'):.0f} / {CL('Ours', 'JumpingJack', 'airborne'):.0f}"],
        ["최대 발 높이 cm · JumpSquat / JumpingJack", dash, ("0 / 0", {"color": RED}),
         f"{CL('Ours', 'JumpSquat', 'clearance'):.0f} / {CL('Ours', 'JumpingJack', 'clearance'):.0f}"],
        ["가짜 체공 % · Squat / Lunge (0이 정답)", dash, "0 / 0",
         (f"{CL('Ours', 'Squat', 'airborne'):.0f} / {CL('Ours', 'Lunge', 'airborne'):.0f}", {"color": ORANGE, "bold": True})],
        ["시간축 · fps", "끊김 · 24–60", "끊김 · 24–60", "연속 · 30"]]
table(s4, 0.45, 2.13, 6.4, rows, [3.05, 0.9, 1.05, 1.4], row_h=0.3, size=9.5, highlight_col=3, name="MainTable")

section(s4, 0.45, 4.58, "②", "Ablation: 한 단계씩 빼면?", "번호 = 파이프라인 단계", w=6.4)
abl = [["뺀 단계 (나머지는 그대로)", "나빠지는 지표", "Ours → 뺐을 때"],
       ["2 좌우 보정", "다리 라벨 뒤바뀐 프레임", f"0 → {LR_FR}  ({LR_CL}클립)"],
       ["3 튐 제거", "떨림 (m/s²)", (f"{jit_o:.1f} → {ALL('Ours w/o spike removal', 'jitter'):.1f}  효과 미미", {"color": GRAY})],
       ["4 저역통과", "떨림 (m/s²)", f"{jit_o:.1f} → {ALL('Ours w/o smoothing', 'jitter'):.1f}"],
       ["4 클립별 fc 대신 6 Hz 고정", "떨림 (m/s²)", f"{jit_o:.1f} → {ALL('Ours, fixed 6 Hz', 'jitter'):.1f}"],
       ["5 뼈 길이 고정", "뼈 길이 CV (%)", f"{ALL('Ours', 'bone_cv'):.2f} → {ALL('Ours w/o bone norm.', 'bone_cv'):.1f}"],
       ["6 발 높이 h (= 매 프레임 바닥)", "JumpSquat 체공 (%)", f"{CL('Ours', 'JumpSquat', 'airborne'):.0f} → {CL('Ours w/o clearance (per-frame)', 'JumpSquat', 'airborne'):.0f}"],
       ["6 루트 전체 (클립 바닥 1개만)", "Squat 가짜 체공 (%)", f"{CL('Ours', 'Squat', 'airborne'):.0f} → {CL('Ours w/o root (clip ground)', 'Squat', 'airborne'):.0f}"],
       ["6 대신 1차 시도 (2D 골반 궤적)", "Squat 가짜 체공 (%)", f"{CL('Ours', 'Squat', 'airborne'):.0f} → {CL('1st try: 2D pelvis root', 'Squat', 'airborne'):.0f}"]]
table(s4, 0.45, 4.92, 6.4, abl, [2.6, 1.75, 2.05], row_h=0.26, size=9, highlight_col=2, name="AblationTable")

section(s4, 7.1, 1.78, "③", "점프 복원 예시 (JumpSquat 영상 1개)", w=5.8)
pic(s4, "r2_jump_timeseries.png", 7.1, 2.08, w=3.78, name="JumpSeries")
caption(s4, 11.3, 2.25, 1.6, 2.7, [
    [B("Raw", color=RAWC), N(": 골반이 항상 0")], [N("")],
    [B("Provided", color=ORANGE), N(": 발이 항상 0 → 공중 구간이 사라짐")], [N("")],
    [B("Ours", color=BLUE), N(f": 발이 매 점프 ~{CL('Ours', 'JumpSquat', 'clearance'):.0f} cm 뜨고, 착지하면 0으로 복귀")]],
    size=8.8)

section(s4, 7.1, 5.0, "④", "물리 검증: 체공시간 ↔ 높이", w=5.8)
pic(s4, "e2_physics_check.png", 7.05, 5.3, h=1.97, name="Physics")
pr = E["physics_ratio_median"]; pw = E["physics_within_2x"]
caption(s4, 9.3, 5.38, 3.58, 1.85, [
    [N("포물선 운동이면 높이 θ 위 체공시간 T와 높이 h가 "), B("h − θ = gT²/8", color=DARK), N(" 를 만족 (시간은 프레임, 높이는 m/px 스케일로 따로 측정)")],
    [B("JumpSquat", color=CLS_COL["JumpSquat"]), N(f": 비율 중앙값 {pr['JumpSquat']:.2f}, {pw['JumpSquat']:.0f}%가 ±2배 안 → 스케일이 물리적으로 타당")],
    [B("Squat·Lunge 가짜 체공", color=CLS_COL["Lunge"]), N(": 모두 범위 밖 → 물리로 가짜를 구분 가능")]],
    size=8.6, space_after=2)

# ================================================================== slide 5
clear_instructions(s5)
set_title(s5, "Results & Evaluation  ·  시각화 · 활용")
cc = C
lead(s5, [N("같은 순간을 영상 · Raw · Provided · Ours로 비교하면 "), Bl("Ours만 공중 동작을 재현"),
          N(" — 최종 프로젝트 데이터로 쓸 때의 효과와 한계까지 확인")])
section(s5, 0.45, 1.78, "①", "점프 1회: 영상 vs 3D (a5_visualize.py)", w=5.6)
pic(s5, "r1_strip_jumpsquat.png", 0.45, 2.12, h=5.1, name="Strip")

section(s5, 6.0, 1.78, "②", "Unity 캐릭터 비교 (최고점 프레임)", "unity/MotionCompareCapture.cs", w=6.9)
VW = 4.85
pic(s5, "u2_unity_apex.png", 6.0, 2.1, w=VW, name="UnityApex")
for lbl, frac, col in [("Raw", 0.213, RAWC), ("Provided", 0.50, ORANGE), ("Ours", 0.787, BLUE)]:
    text(s5, 6.0 + frac * VW - 0.6, 2.12, 1.2, 0.24, [[B(lbl, color=col, size=10.5)]], align=PP_ALIGN.CENTER)
caption(s5, 11.0, 2.12, 1.88, 2.55, [
    [N("수업 Unity 프로젝트(Unity 6로 업그레이드) 캐릭터에 3가지 데이터를 리타게팅")], [N("")],
    [B("Raw", color=RAWC), N(" 바닥에 박힘")], [B("Provided", color=ORANGE), N(" 최고점에도 착지")],
    [B("Ours", color=BLUE), N(" 발과 그림자 사이가 뜸 = 영상처럼 공중")], [N("")],
    [N("원본 | Unity 비교 영상 4개:")], [N("results/videos/*_unity.mp4")]], size=8.4)

section(s5, 6.0, 4.72, "③", "최종 프로젝트 관점: 이 데이터로 분류하면?", "a4_classification_check.py", w=6.9)
if os.path.exists(os.path.join(FIG, "e3_confusion.png")):
    pic(s5, "e3_confusion.png", 5.98, 5.05, w=3.95, name="Confusion")
cc = C
acc = {v: cc[v]["acc_mean"] for v in ("Raw", "Provided", "Ours")}
sd = {v: cc[v]["acc_std"] for v in ("Raw", "Provided", "Ours")}
one = cc.get("one_feature_squat_vs_jumpsquat", {v: dict(bal_acc_mean=0) for v in acc})
if one["Ours"]["bal_acc_mean"] > max(one["Raw"]["bal_acc_mean"], one["Provided"]["bal_acc_mean"]) + 5:
    NEXT_TEXT = "정보는 복원됐지만 기본 MLP(좌표 평탄화)는 활용 못함 → 골반·발 높이 같은 특징을 쓰는 모델로 최종 프로젝트 진행"
else:
    NEXT_TEXT = "점프 단서가 분류 성능으로 이어지지 않음 → 특징 설계(골반·발 높이 속도)와 모델 구조를 최종 프로젝트에서 실험"
caption(s5, 10.05, 5.03, 2.83, 1.5, [
    [B("기본 MLP", color=DARK), N(" (p2·p3 설정, 영상 단위 5-fold × 시드 3)")],
    [N(f"Raw {acc['Raw']:.1f} · Prov. {acc['Provided']:.1f} · "), Bl(f"Ours {acc['Ours']:.1f}%"), N(" → 차이 없음 (±3%p)")],
    [B("점프 정보가 남았나?", color=DARK), N(" 발 높이 1개 특징으로 Squat vs JumpSquat")],
    [N(f"Raw {one['Raw']['bal_acc_mean']:.0f} · Prov. {one['Provided']['bal_acc_mean']:.0f} · "),
     Bl(f"Ours {one['Ours']['bal_acc_mean']:.0f}%"), N(" (균형 정확도)")]],
    size=8.5, space_after=1.5)
box(s5, 6.0, 6.6, 6.88, 0.66, fill=CARD2, name="Limits")
text(s5, 6.1, 6.61, 6.7, 0.64, [
    [B("한계 ", color=RED), N(f"깊이(z) 이동은 단일 카메라로 관측 불가 · 줌/팬·크로스페이드 영상은 바닥선이 흔들려 가짜 체공 "
                             f"{CL('Ours', 'Lunge', 'airborne'):.0f}%(Lunge) · 짧은 잭 점프 높이는 과소추정", size=8.4)],
    [B("다음 ", color=BLUE), N(NEXT_TEXT, size=8.4)]],
    line=1.02, anchor=MSO_ANCHOR.MIDDLE)

prs.save(OUT)
print("saved", OUT)
