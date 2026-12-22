# -*- coding: utf-8 -*-
"""在 PPT 第 5 页后插入「载波相位 RTK 扩展」页，并同步第 5 页与总结页文字"""
import os, shutil, tempfile
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PPTX = os.path.join(os.path.dirname(ROOT), '课程资料', '初版汇报', '题目2-汇报PPT-月球南极局部卫星导航方案.pptx')
BAK = os.path.join(tempfile.gettempdir(), 'pit_view_proto', 'backup_before_rtk_slide.pptx')

FONT = 'Microsoft YaHei'
TEAL = '1C6E7D'
GOLD = 'F2B84B'
DARK = '0B1D2E'
BODY = '14213D'
GRAY = '5B6770'
LINE = 'D5DDE2'


def _set_run_font(run, size, bold=False, color=BODY, italic=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.name = FONT
    run.font.color.rgb = RGBColor.from_string(color)
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn('a:ea'))
    if ea is None:
        ea = rPr.makeelement(qn('a:ea'), {})
        rPr.append(ea)
    ea.set('typeface', FONT)


def add_text(slide, x, y, w, h, paras, line_spacing=1.0, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    bodyPr = tf._txBody.find(qn('a:bodyPr'))
    for tag in ('a:spAutoFit', 'a:normAutofit', 'a:noAutofit'):
        for e in bodyPr.findall(qn(tag)):
            bodyPr.remove(e)
    bodyPr.append(bodyPr.makeelement(qn('a:noAutofit'), {}))
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_after = Pt(0)
        p.space_before = Pt(0)
        runs = para if isinstance(para, list) else [para]
        for item in runs:
            text, size, bold, color = item
            r = p.add_run()
            r.text = text
            _set_run_font(r, size, bold, color)
    return tb


def add_card(slide, x, y, w, h, accent=TEAL):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.adjustments[0] = 0.08
    card.fill.solid()
    card.fill.fore_color.rgb = RGBColor.from_string('FFFFFF')
    card.line.color.rgb = RGBColor.from_string(LINE)
    card.line.width = Pt(0.75)
    card.shadow.inherit = False
    card.text_frame.text = ''
    bar = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(0.055), Inches(h))
    bar.adjustments[0] = 0.0
    bar.fill.solid()
    bar.fill.fore_color.rgb = RGBColor.from_string(accent)
    bar.line.fill.background()
    bar.shadow.inherit = False
    return card


def set_cell(cell, text, size=9.6, bold=False, color=BODY, align=PP_ALIGN.CENTER):
    cell.fill.solid()
    cell.fill.fore_color.rgb = RGBColor.from_string('FFFFFF')
    cell.margin_left = cell.margin_right = Inches(0.04)
    cell.margin_top = cell.margin_bottom = Inches(0.02)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = 1.0
    p.space_before = Pt(0); p.space_after = Pt(0)
    r = p.add_run()
    r.text = text
    _set_run_font(r, size, bold, color)


def set_cell_borders(cell, color=LINE, w=9525, bottom_color=None, bottom_w=None):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ('a:lnL', 'a:lnR', 'a:lnT', 'a:lnB'):
        for e in tcPr.findall(qn(tag)):
            tcPr.remove(e)
    specs = [('a:lnL', color, w), ('a:lnR', color, w), ('a:lnT', color, w),
             ('a:lnB', bottom_color or color, bottom_w or w)]
    for i, (tag, col, ww) in enumerate(specs):
        ln = tcPr.makeelement(qn(tag), {'w': str(ww), 'cap': 'flat', 'cmpd': 'sng', 'algn': 'ctr'})
        fill = ln.makeelement(qn('a:solidFill'), {})
        clr = fill.makeelement(qn('a:srgbClr'), {'val': col})
        fill.append(clr)
        ln.append(fill)
        ln.append(ln.makeelement(qn('a:prstDash'), {'val': 'solid'}))
        tcPr.insert(i, ln)


def replace_text(shape, new_text):
    """替换文本框文字，保留首个 run 的样式"""
    tf = shape.text_frame
    p = tf.paragraphs[0]
    assert len(tf.paragraphs) == 1, len(tf.paragraphs)
    runs = p.runs
    runs[0].text = new_text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)


def main():
    if not os.path.exists(BAK):
        os.makedirs(os.path.dirname(BAK), exist_ok=True)
        shutil.copy2(PPTX, BAK)
    prs = Presentation(PPTX)
    if len(prs.slides) != 10:
        raise RuntimeError('expected 10 slides, got %d' % len(prs.slides))

    # 第 5 页与总结页文字同步
    s5 = prs.slides[4]
    for sh in s5.shapes:
        if sh.has_text_frame:
            t = sh.text_frame.text
            if t.startswith('原子钟组 + 差分改正'):
                replace_text(sh, '原子钟组 + 差分/载波相位：坑底 5.2 m → 3.3 m；载波相位 RTK 扩展 → 厘米级（下页）')
            elif t.startswith('关键证据：文献 3 信标'):
                replace_text(sh, '关键证据：文献 3 信标 GDOP 16.2→1.6；本仿真坑底 3 信标三维 50.1→5.2 m，B1 差分 3.3 m；载波相位 RTK 固定解 2.4 cm')
    s10 = prs.slides[9]
    for sh in s10.shapes:
        if sh.has_text_frame and sh.text_frame.text.startswith('整月 1σ 三维：50.1'):
            replace_text(sh, '整月三维：50.1 → 5.2 → 3.3 m；载波 RTK 2.4 cm')

    # 新建第 6 页（Blank 版式）
    layout = next(l for l in prs.slide_layouts if l.name == 'Blank')
    s = prs.slides.add_slide(layout)
    try:
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    except Exception:
        pass

    # 标题与副标题
    add_text(s, 0.65, 0.38, 11.9, 0.70, [('载波相位 RTK 扩展：从伪距差分 3.3 m 到厘米级', 28, True, DARK)])
    add_text(s, 0.65, 1.06, 12.0, 0.26, [[('REF(B1) ↔ 坑底用户双差载波相位', 12, False, GRAY),
        (' ｜ 双频宽巷 + LAMBDA 整周固定 ｜ GMAT 3 历元 72 h + LOLA 20 m DEM 实测站址验证', 12, False, GRAY)]])

    # 左上：双差模型与固定链路
    add_card(s, 0.65, 1.50, 6.12, 2.50, TEAL)
    add_text(s, 0.88, 1.63, 5.65, 0.28, [('双差模型与固定链路', 11.5, True, TEAL)])
    bullets1 = [
        '• 载波相位 Φ = (ρ + c·δt)/λ + N + ε；月面本地链路 I、T ≈ 0',
        '• 双差 ∇ΔΦ = ∇Δρ/λ + ∇ΔN + ∇Δε：消去接收机钟差、源钟差、相对论项与星历公共项',
        '• 双频 S1 2245 MHz / S2 2492 MHz：宽巷 λ_WL = 1.214 m 先固定；L1/L2 + 码联合 WLS → LAMBDA 固定 N₁',
        '• 公共源：共视卫星 6.19 颗（5–7）+ B1 导频 + B2/B3 = 9.19 源；72 h 可用性 100%',
        '• 固定判据：ratio > 3 且固定后相位残差 RMS < 15 mm；失锁回退伪距差分 3.3 m',
    ]
    add_text(s, 0.88, 1.96, 5.70, 1.95, [(b, 10.7, False, BODY) for b in bullets1], line_spacing=1.25)

    # 左下：升级清单
    add_card(s, 0.65, 4.15, 6.12, 2.17, GOLD)
    add_text(s, 0.88, 4.27, 5.65, 0.28, [('系统升级清单（不改星座与站址）', 11.5, True, TEAL)])
    bullets2 = [
        '• REF(B1)：原子钟组 + 连续相干导频 + 参考接收机 + 激光反射器；坐标标定 ≤ 1.5 cm',
        '• 信标 B2–B6：加连续相干导频（FDMA / 低功率，测距仍走脉冲 TDMA）；坐标 ≤ 1.5 cm',
        '• ELFO / 用户：连续载波导频；PLL + IMU/相机辅助周跳；输出 伪距 → 浮点 → 固定',
    ]
    add_text(s, 0.88, 4.62, 5.70, 1.55, [(b, 10.3, False, BODY) for b in bullets2], line_spacing=1.28)

    # 右上：验证结果
    add_card(s, 7.05, 1.50, 5.63, 3.52, TEAL)
    add_text(s, 7.28, 1.63, 5.20, 0.28, [('验证结果：72 h · 基线 11.48 km · 真值=DEM 坐标', 11.5, True, TEAL)])
    add_text(s, 7.28, 1.93, 5.20, 0.22, [('3 信标公共源 9.19；固定解水平 1.1 cm、垂直 2.0–2.1 cm（RMS）', 9.2, False, GRAY)])

    rows = [
        ('配置', '1 min', '5 min', '10 min', '3D RMS / cm', 'P95 / cm'),
        ('双频 S1+S2 · 3 信标', '56.2%', '69.4%', '73.1%', '2.3–2.4', '3.5–4.2'),
        ('单频 S1 · 3 信标', '21.9%', '28.6%', '24.9%', '3.2–3.4', '6.2–6.5'),
        ('双频 S1+S2 · 6 信标', '33.3%', '33.5%', '—', '3.7–3.9', '5.3–5.4'),
    ]
    nrows, ncols = len(rows), len(rows[0])
    tx, ty, tw = 7.28, 2.20, 5.18
    rh = [0.32, 0.33, 0.33, 0.33]
    gf = s.shapes.add_table(nrows, ncols, Inches(tx), Inches(ty), Inches(tw), Inches(sum(rh)))
    tbl = gf.table
    tbl.first_row = False
    tbl.horz_banding = False
    cw = [1.52, 0.58, 0.58, 0.64, 0.99, 0.87]
    for i, ww in enumerate(cw):
        tbl.columns[i].width = Inches(ww)
    for i, hh in enumerate(rh):
        tbl.rows[i].height = Inches(hh)
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            if ri == 0:
                set_cell(cell, val, size=9.2, bold=True, color=TEAL)
                set_cell_borders(cell, bottom_color=TEAL, bottom_w=12700)
            else:
                is_main = (ri == 1)
                set_cell(cell, val, size=9.4 if ci > 0 else 9.2, bold=(ci == 0 or is_main),
                         color=BODY if ci == 0 else (TEAL if is_main else BODY),
                         align=PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER)
                set_cell_borders(cell)

    notes = [
        '• 固定解最大误差 5.7 cm，未出现 13 cm 整周错固定；单频 S1 固定率仅 22–29%、P95 6.5 cm',
        '• 6 信标反降至 33%：额外信标标定/多径偏差进入双差 → 须 cm 级联测；3 信标为基本集，4–6 仅冗余',
        '• 未固定窗口：浮点模糊度落在半周边界被 ratio 判拒 → 可用 PAR 部分固定与更优标定提升',
    ]
    add_text(s, 7.28, 3.76, 5.20, 1.10, [(b, 9.1, False, BODY) for b in notes], line_spacing=1.16)

    # 右下：结论
    add_card(s, 7.05, 5.18, 5.63, 1.14, GOLD)
    add_text(s, 7.28, 5.28, 5.20, 0.24, [('结论', 11.5, True, TEAL)])
    add_text(s, 7.28, 5.58, 5.20, 0.66, [[('双频 1 min 固定率 56.2%、10 min 73.1%，固定解 3D RMS 2.3–2.4 cm：', 9.8, True, BODY),
                                             ('伪距差分 3.3 m → 厘米级目标验证通过；双频固定率约为单频 2.5 倍、垂向 P95 由 6.5 → 4.2 cm。', 9.8, False, BODY)]],
                                           line_spacing=1.16)

    # 底部验证说明
    cap = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(6.55), Inches(12.03), Inches(0.42))
    cap.adjustments[0] = 0.08
    cap.fill.solid(); cap.fill.fore_color.rgb = RGBColor.from_string('FFFFFF')
    cap.line.color.rgb = RGBColor.from_string(LINE); cap.line.width = Pt(0.75)
    cap.shadow.inherit = False
    add_text(s, 0.85, 6.62, 11.65, 0.28, [('验证：scripts/verify_rtk.py｜GMAT 3 历元 72 h + LOLA 20 m DEM 实测 B1–B6｜误差模型：载波多径 5–8 mm、码多径 0.08/0.035 m、信标坐标 1.5 cm、星历 10 m｜判据 ratio>3、残差<15 mm', 8.6, False, GRAY)])

    # 移动到第 6 页（索引 5）
    sldIdLst = prs.slides._sldIdLst
    new_id = sldIdLst[-1]
    sldIdLst.remove(new_id)
    sldIdLst.insert(5, new_id)
    prs.save(PPTX)
    print('inserted RTK slide at position 6; slides =', len(prs.slides))


if __name__ == '__main__':
    main()
