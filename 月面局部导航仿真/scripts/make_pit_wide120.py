# -*- coding: utf-8 -*-
"""
坑底 120° 广角透视静态图（非鱼眼；真实 LOLA DEM + ELFO 轨道 + 天球网格 + 信标）
- 120° 水平视场广角透视（rectilinear），相机位于坑底用户点，上仰 24°，朝向方位 180°
- 覆盖方位约 120°–240°、仰角约 −19°–52°；视野内含 B2、B3 信标与两轨道面卫星弧段
- 输出 2560x1440 PNG（上方为渲染画面，下方白底读图说明与图例），直接用于 PPT
"""
import os, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import uniform_filter
import make_pit_view as mv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'figures')

W, H = 2560, 1440
Y0, YB = 60, 1040            # 渲染画面带（2560x1040，宽高比 2.46:1）
HFOV = 120.0
CAM_AZ, CAM_EL = 180.0, 24.0

TRACK_COLORS = [(45, 219, 180), (80, 238, 221), (30, 194, 183), (112, 246, 211), (149, 235, 240),      # ELFO 11–15
                (255, 183, 77), (255, 213, 79), (255, 138, 101)]      # ELFO 21–23

F_TITLE = r'C:/Windows/Fonts/msyhbd.ttc'
F_REG = r'C:/Windows/Fonts/msyh.ttc'

_TX = np.tan(np.radians(HFOV / 2))
_TY = _TX * YB / W


def cam_basis(az_c, el_c):
    az = np.radians(az_c); el = np.radians(el_c)
    fwd = np.cos(el) * (np.sin(az) * mv.E_L + np.cos(az) * mv.N_L) + np.sin(el) * mv.U_L
    right = np.cos(az) * mv.E_L - np.sin(az) * mv.N_L
    upv = -np.sin(el) * (np.sin(az) * mv.E_L + np.cos(az) * mv.N_L) + np.cos(el) * mv.U_L
    return fwd, right, upv


def make_proj(fwd, right, upv):
    def proj(az, el):
        a = np.radians(np.asarray(az, dtype=float)); e = np.radians(np.asarray(el, dtype=float))
        d = ((np.cos(e) * np.sin(a))[..., None] * mv.E_L + (np.cos(e) * np.cos(a))[..., None] * mv.N_L +
             np.sin(e)[..., None] * mv.U_L)
        zc = d @ fwd
        zc_s = np.where(np.abs(zc) < 1e-6, 1e-6, zc)
        x = ((d @ right) / zc_s / _TX + 1) / 2 * W
        y = Y0 + (1 - (d @ upv) / zc_s / _TY) / 2 * YB
        return x, y, zc

    return proj


def render_view(fwd, right, upv):
    Hg, ROW0, COL0, OFF, PIX = mv.load_terrain()
    nr, nc = Hg.shape
    xu, yu, e_l, n_l, u_l = mv.build_basis()

    def sample(F, x, y):
        ci = OFF + x / PIX - COL0
        ri = OFF - y / PIX - ROW0
        c0 = np.floor(ci).astype(np.int32); r0 = np.floor(ri).astype(np.int32)
        valid = (c0 >= 0) & (c0 < nc - 1) & (r0 >= 0) & (r0 < nr - 1)
        c0c = np.clip(c0, 0, nc - 2); r0c = np.clip(r0, 0, nr - 2)
        fc = np.clip(ci - c0, 0, 1).astype(np.float32); fr = np.clip(ri - r0, 0, 1).astype(np.float32)
        v = (F[r0c, c0c] * (1 - fc) * (1 - fr) + F[r0c, c0c + 1] * fc * (1 - fr) +
             F[r0c + 1, c0c] * (1 - fc) * fr + F[r0c + 1, c0c + 1] * fc * fr)
        return v.astype(np.float32), valid

    gcol = np.gradient(Hg, axis=1) / PIX
    grow = np.gradient(Hg, axis=0) / PIX
    nxg = -gcol; nyg = grow; nzg = np.ones_like(Hg)
    nrm = np.sqrt(nxg ** 2 + nyg ** 2 + nzg ** 2)
    nxg /= nrm; nyg /= nrm; nzg /= nrm
    nxg = uniform_filter(nxg, 3); nyg = uniform_filter(nyg, 3); nzg = uniform_filter(nzg, 3)
    nrm = np.sqrt(nxg ** 2 + nyg ** 2 + nzg ** 2)
    nxg /= nrm; nyg /= nrm; nzg /= nrm
    z0 = float(sample(Hg, np.array([xu], np.float32), np.array([yu], np.float32))[0][0]) + 0.002

    uu = ((np.arange(W) + 0.5) / W * 2 - 1).astype(np.float32)
    vv = (1 - (np.arange(YB) + 0.5) / YB * 2).astype(np.float32)
    U, V = np.meshgrid(uu, vv)
    d = (fwd[None, None, :] + (U * _TX)[..., None] * right[None, None, :] + (V * _TY)[..., None] * upv[None, None, :])
    d = (d / np.linalg.norm(d, axis=-1, keepdims=True)).astype(np.float32)
    el_deg = np.degrees(np.arcsin(np.clip(d @ u_l, -1, 1))).astype(np.float32)
    az_deg = (np.degrees(np.arctan2(d @ e_l, d @ n_l)) % 360.0).astype(np.float32)
    hor = mv.horizon_at(az_deg).astype(np.float32)
    terrain = el_deg < hor + 0.15
    sky = ~terrain

    t0 = time.time()
    df = d.reshape(-1, 3)
    ph = np.flatnonzero(terrain.ravel())
    dxr = df[ph, 0].copy(); dyr = df[ph, 1].copy(); dzr = df[ph, 2].copy()
    dh = np.hypot(dxr, dyr)
    ux = dxr / np.maximum(dh, 1e-6); uy = dyr / np.maximum(dh, 1e-6); slope = dzr / np.maximum(dh, 1e-6)

    s = np.full(len(ph), 0.0005, np.float32)
    lo_a = np.zeros(len(ph), np.float32); hi_a = lo_a.copy(); hit = np.zeros(len(ph), bool)
    idx = np.arange(len(ph))
    for it in range(280):
        if idx.size == 0:
            break
        sp = s[idx]; si = sp * 1.05; s[idx] = si
        hs, valid = sample(Hg, xu + ux[idx] * si, yu + uy[idx] * si)
        zz = z0 + slope[idx] * si
        ihit = valid & (zz < hs)
        isky = (~valid) | (zz > 2.05) | (si > 22.0)
        hh = idx[ihit]
        hit[hh] = True
        lo_a[hh] = sp[ihit]; hi_a[hh] = si[ihit]
        idx = idx[(~ihit) & (~isky)]
    hh = np.flatnonzero(hit)
    l = lo_a[hh]; h = hi_a[hh]
    for _ in range(9):
        mid = (l + h) * 0.5
        hm, _ = sample(Hg, xu + ux[hh] * mid, yu + uy[hh] * mid)
        under = (z0 + slope[hh] * mid) < hm
        h = np.where(under, mid, h); l = np.where(under, l, mid)
    t = (l + h) * 0.5
    x = xu + ux[hh] * t; y = yu + uy[hh] * t
    nx, _ = sample(nxg, x, y); ny, _ = sample(nyg, x, y); nz, _ = sample(nzg, x, y)
    saz, sel = np.radians(215.0), np.radians(10.0)
    L = np.cos(sel) * (np.sin(saz) * mv.E_L + np.cos(saz) * mv.N_L) + np.sin(sel) * mv.U_L
    L = L / np.linalg.norm(L)
    diff = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
    fill = np.clip(nx * (-dxr[hh]) + ny * (-dyr[hh]) + nz * (-dzr[hh]), 0, 1)
    att = 1.0 / (1.0 + (t / 14.0) ** 1.15) * 0.55 + 0.45
    lum = 0.10 + (0.84 * diff + 0.40 * fill) * att
    base = np.array([0.53, 0.525, 0.515], np.float32)
    terr_cols = np.zeros((len(ph), 3), np.float32)
    terr_cols[:] = (0.12, 0.12, 0.13)
    terr_cols[hh] = np.clip(lum[:, None] * base[None, :], 0, 1) ** (1 / 2.2)
    print('terrain march: %d px, %.1fs' % (len(ph), time.time() - t0))

    view = np.empty((YB * W, 3), np.float32)
    view[sky.ravel()] = (0.014, 0.022, 0.052)
    view[ph] = terr_cols
    view = (np.clip(view, 0, 1).reshape(YB, W, 3) * 255).astype(np.uint8)
    canvas = np.ones((H, W, 3), np.uint8) * 255
    canvas[Y0:Y0 + YB] = view
    return canvas, sky


def pill(dr, x, y, text, font, fg, bg=(8, 12, 22, 205), pad=10):
    bb = dr.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    box = [x - tw / 2 - pad, y - th / 2 - pad - 4, x + tw / 2 + pad, y + th / 2 + pad + 4]
    dr.rounded_rectangle(box, radius=14, fill=bg)
    dr.text((x - tw / 2 - bb[0], y - th / 2 - bb[1] - 4), text, font=font, fill=fg)


def main():
    fwd, right, upv = cam_basis(CAM_AZ, CAM_EL)
    proj = make_proj(fwd, right, upv)
    base, sky = render_view(fwd, right, upv)
    az_all, el_all = mv.elfo_tracks()
    img = Image.fromarray(base, 'RGB').convert('RGBA')

    ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    f_big = ImageFont.truetype(F_TITLE, 48)
    f_lab = ImageFont.truetype(F_REG, 36)
    f_sm = ImageFont.truetype(F_REG, 31)
    f_g = ImageFont.truetype(F_REG, 34)
    f_gb = ImageFont.truetype(F_TITLE, 38)

    # 星点
    rng = np.random.default_rng(11)
    ys0 = rng.integers(Y0, Y0 + YB, 2600)
    xs0 = rng.integers(0, W, 2600)
    br = rng.uniform(0.25, 1.0, 2600) ** 2.2
    sky_full = np.zeros((H, W), bool)
    sky_full[Y0:Y0 + YB] = sky
    for x0, y0, b in zip(xs0, ys0, br):
        if sky_full[y0, x0]:
            rr = 2 if b > 0.78 else 1
            c = int(120 + 135 * b)
            dr.ellipse([x0 - rr, y0 - rr, x0 + rr, y0 + rr], fill=(c, c, min(255, c + 18), 255))

    # 天球网格：仰角圈 25°–50°（每 5°）
    for elv in (25.0, 30.0, 35.0, 40.0, 45.0, 50.0):
        azs = np.arange(90.0, 270.0, 1.0)
        xs, ys, zc = proj(azs, np.full_like(azs, elv))
        pts = [(float(a), float(b)) for a, b, z, x in zip(xs, ys, zc, azs * 0.0) if z > 0.05]
        if len(pts) < 2:
            continue
        major = elv in (30.0, 40.0, 50.0)
        col = (128, 148, 172, 225) if major else (88, 104, 126, 195)
        dr.line(pts, fill=col, width=4 if major else 3)
    # 方位线每 30°
    for a0 in range(120, 250, 30):
        els = np.arange(24.0, 54.01, 1.0)
        xs, ys, zc = proj(np.full_like(els, float(a0)), els)
        pts = [(float(x), float(y)) for x, y, z in zip(xs, ys, zc) if z > 0.05]
        if len(pts) < 2:
            continue
        major = a0 % 90 == 0
        col = (116, 136, 160, 220) if major else (86, 102, 124, 195)
        dr.line(pts, fill=col, width=4 if major else 3)

    # ELFO 8 星可见轨道（按轨道面配色，带柔光）
    vis_all = el_all > mv.horizon_at(az_all)
    for j in range(8):
        col = TRACK_COLORS[j]
        az = az_all[:, j]; el = el_all[:, j]; v = vis_all[:, j]
        i = 0
        while i < len(v):
            if not v[i]:
                i += 1
                continue
            k = i
            while k + 1 < len(v) and v[k + 1]:
                k += 1
            if k - i >= 3:
                xs, ys, zc = proj(az[i:k + 1], el[i:k + 1])
                pts = [(float(x), float(y)) for x, y, z in zip(xs, ys, zc) if z > 0.05]
                if len(pts) > 2:
                    dr.line(pts, fill=(col[0], col[1], col[2], 80), width=20, joint='curve')
                    dr.line(pts, fill=col + (255,), width=9, joint='curve')
            i = k + 1

    # 网格标注
    for elv in (30, 40, 50):
        for a_lab in (150.0, 210.0):
            px, py, zc = proj(a_lab, float(elv))
            if float(zc) > 0.1 and 40 < float(px) < W - 40 and Y0 + 20 < float(py) < Y0 + YB - 10:
                pill(dr, float(px) + 58, float(py), '%d°' % elv, f_g, (176, 192, 214, 255), pad=8)
    for a0 in (150, 180, 210):
        px, py, zc = proj(float(a0), 25.0)
        px, py = float(px), float(py)
        if a0 % 90 == 0:
            pill(dr, px - 10, py, 'S %d°' % a0, f_gb, (226, 235, 248, 255), pad=9)
        else:
            pill(dr, px, py, '%d°' % a0, f_g, (170, 188, 210, 255), pad=8)

    # t=0 卫星位置
    for j in range(8):
        if vis_all[0, j]:
            x, y, zc = proj(az_all[0, j], el_all[0, j])
            x, y = float(x), float(y)
            if float(zc) > 0 and Y0 - 30 <= y <= Y0 + YB + 30:
                col = TRACK_COLORS[j]
                dr.ellipse([x - 22, y - 22, x + 22, y + 22], fill=(4, 8, 18, 210))
                dr.ellipse([x - 16, y - 16, x + 16, y + 16], fill=(255, 255, 255, 255))
                dr.ellipse([x - 11, y - 11, x + 11, y + 11], fill=col + (255,))

    # 视野内信标 B2 / B3
    for name, baz, bel in [('B2', 129.6, 22.3), ('B3', 230.4, 21.4)]:
        px, py, zc = proj(baz, bel)
        px, py = float(px), float(py)
        tx = min(max(px, 240), W - 240)
        ty = py + 150
        dr.line([px, py, tx, ty - 62], fill=(255, 255, 255, 220), width=6)
        dr.line([px, py, tx, ty - 62], fill=(196, 44, 34, 240), width=3)
        dr.ellipse([px - 22, py - 22, px + 22, py + 22], fill=(255, 255, 255, 255))
        dr.ellipse([px - 15, py - 15, px + 15, py + 15], fill=(232, 62, 50, 255))
        bb1 = dr.textbbox((0, 0), '%s 信标' % name, font=f_gb)
        bb2 = dr.textbbox((0, 0), 'az %.1f° · 仰角 %.1f°' % (baz, bel), font=f_sm)
        wbox = max(bb1[2] - bb1[0], bb2[2] - bb2[0]) + 48
        dr.rounded_rectangle([tx - wbox / 2, ty - 66, tx + wbox / 2, ty + 64], radius=16, fill=(8, 12, 22, 212))
        dr.text((tx - (bb1[2] - bb1[0]) / 2, ty - 62), '%s 信标' % name, font=f_gb, fill=(255, 130, 118, 255))
        dr.text((tx - (bb2[2] - bb2[0]) / 2, ty + 2), 'az %.1f° · 仰角 %.1f°' % (baz, bel), font=f_sm,
                fill=(255, 214, 204, 255))

    # 仅保留渲染画面带内的图层
    ov_np = np.asarray(ov).copy()
    keep = np.zeros((H, W), np.float32)
    keep[Y0:Y0 + YB] = 1.0
    ov_np[:, :, 3] = (ov_np[:, :, 3].astype(np.float32) * keep).astype(np.uint8)
    img = Image.alpha_composite(img, Image.fromarray(ov_np, 'RGBA'))

    # 白底：下方读图说明与图例
    ov2 = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov2)
    by = Y0 + YB + 22
    dr.text((62, by), '读图', font=f_big, fill=(11, 29, 46, 255))
    notes = ['120° 广角透视镜头（水平 HFOV 120°、上仰 24°、朝向 az 180°；非鱼眼）',
             '视野方位约 120°–240°，仰角约 −11°–59°；灰蓝网格：仰角圈 25°–50°（每 5°）、方位线每 30°',
             '灰色：真实 DEM 坑壁 / 坑底，地形地平线 20.1°–22.9°｜轨迹：首日 8 星 24 h 可见弧段（圆点为 t = 0 位置）']
    for i, s in enumerate(notes):
        dr.text((62, by + 64 + i * 46), s, font=f_sm, fill=(72, 84, 98, 255))
    dr.text((62, by + 64 + 3 * 46), '注：B1（az 350°）在本视野外；B2、B3 位于坑缘', font=f_sm, fill=(176, 58, 46, 255))

    gx = 1890
    dr.text((gx, by), '图例', font=f_big, fill=(11, 29, 46, 255))
    yy = by + 64
    for name, cols in [('S1–S5（轨道面 A）', TRACK_COLORS[:5]),
                       ('S6–S8（轨道面 B）', TRACK_COLORS[5:])]:
        for k, c in enumerate(cols):
            dr.line([gx, yy + 8 + k * 10, gx + 70, yy + 8 + k * 10], fill=c + (255,), width=7)
        dr.text((gx + 88, yy + 2), name, font=f_lab, fill=(36, 48, 62, 255))
        yy += 58
    dr.ellipse([gx + 10, yy - 2, gx + 38, yy + 26], fill=(255, 255, 255, 255), outline=(60, 70, 84, 255), width=4)
    dr.ellipse([gx + 16, yy + 4, gx + 32, yy + 20], fill=(120, 170, 220, 255))
    dr.text((gx + 88, yy - 2), '卫星位置（t = 0）', font=f_sm, fill=(36, 48, 62, 255))
    yy += 44
    dr.ellipse([gx + 6, yy - 2, gx + 42, yy + 34], fill=(232, 62, 50, 255), outline=(120, 38, 30, 255), width=4)
    dr.text((gx + 88, yy - 2), '坑缘信标 B2 / B3', font=f_sm, fill=(36, 48, 62, 255))

    img = Image.alpha_composite(img, ov2).convert('RGB')
    out = os.path.join(OUT, 'pit_view_wide120.png')
    img.save(out)
    print('saved', out, img.size)


if __name__ == '__main__':
    main()


