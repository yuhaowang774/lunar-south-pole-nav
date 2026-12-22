# -*- coding: utf-8 -*-
"""
坑底第一人称视角 · 人眼视角（真实 LOLA DEM 三维渲染 + ELFO 卫星轨迹）
- 相机位于沙克尔顿坑底用户点 (-89.66S, 129.2E)，眼高 2 m
- 以 LOLA LDEM_875S_20M (20 m/px) 高度场逐像素光线求交，生成 360° 柱面全景源图
- 源全景天空叠加 ELFO 8 星 24 h 可见轨迹（GMAT 月心月固星历）
- 每帧按 62° 水平视场的人眼透视镜头重投影，输出 24 s 无缝循环环视 MP4
"""
import os, sys, time, subprocess
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import uniform_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
OUT = os.path.join(ROOT, 'figures')
CACHE = os.path.join(ROOT, 'pit_view_cache')
os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)

# 源全景（柱面）: 24 px/deg, 方位 360°, 仰角 -2..50
PX_PER_DEG = 24.0
EW = int(360 * PX_PER_DEG)            # 8640
S_EL_TOP, S_EL_BOT = 50.0, -2.0
EH = int((S_EL_TOP - S_EL_BOT) * PX_PER_DEG)   # 1248
EYE_KM = 0.002

# 输出视频（人眼透视镜头）
VW, VH = 1600, 900
HFOV = 64.0           # 水平视场（接近人眼舒适视野）
CAM_EL = 30.0         # 镜头上仰 30°，坑缘上方天空完整呈现 21°–49° 卫星轨迹
DUR = 24.0; FPS = 30
START_AZ = 235.0      # 起始朝向坑缘 B3 与卫星轨迹富集方位

beacons = [('B1', 350.0, 20.5), ('B2', 129.6, 22.3), ('B3', 230.4, 21.4)]

# ELFO 8 星轨迹配色
SAT_COLORS = [(229, 115, 115), (255, 183, 77), (255, 241, 118), (174, 213, 129),
              (77, 208, 225), (100, 181, 246), (149, 117, 205), (240, 98, 146)]


def load_horizon():
    a = np.loadtxt(os.path.join(ROOT, 'results', 'horizon_profile.csv'), delimiter=',', skiprows=1)
    return a[:, 1]


_H_EL = load_horizon()


def horizon_at(az):
    return _H_EL[np.floor((np.asarray(az) % 360.0) / 0.5).astype(int) % 720]


def load_terrain():
    DEM = np.load(os.path.join(DATA, 'dem', 'shackleton_20m.npy'))
    META = np.load(os.path.join(DATA, 'dem', 'shackleton_20m_meta.npz'))
    H = (DEM.astype(np.float32) * 0.5 / 1000.0)
    return H, float(META['row0']), float(META['col0']), float(META['offset']), float(META['pix_km'])


def build_basis():
    R = 1737.4
    plat, plon = -89.66, 129.20
    pr = 2 * R * np.tan(np.radians((90 + plat) / 2))
    xu = pr * np.sin(np.radians(plon)); yu = pr * np.cos(np.radians(plon))
    ulat, ulon = np.radians(plat), np.radians(plon)
    east3 = np.array([-np.sin(ulon), np.cos(ulon), 0.0])
    north3 = np.array([-np.sin(ulat) * np.cos(ulon), -np.sin(ulat) * np.sin(ulon), np.cos(ulat)])
    up3 = np.array([np.cos(ulat) * np.cos(ulon), np.cos(ulat) * np.sin(ulon), np.sin(ulat)])

    def to_local(v):   # MCMF -> 局部栅格坐标 (X, Y, alt)，与 postprocess.py 的 POS/LON 定义一致
        return np.array([v[1], v[0], -v[2]])
    return xu, yu, to_local(east3), to_local(north3), to_local(up3)


def elfo_tracks():
    """读取 ep1 24 h 星历 -> 坑底站心 az/el 数组 (1440, 8)"""
    arr = np.loadtxt(os.path.join(DATA, 'elfo8_moonfixed_60s_ep1.txt'), skiprows=1)
    pos = arr[:1440, 1:].reshape(1440, 8, 3)
    xu, yu, e_l, n_l, u_l = build_basis()
    R = 1737.4
    H, ROW0, COL0, OFF, PIX = load_terrain()
    zg = float(H[int(round(OFF - yu / PIX - ROW0)), int(round(OFF + xu / PIX - COL0))])
    lat = -np.degrees(np.pi / 2 - 2 * np.arctan(np.hypot(xu, yu) / (2 * R)))
    lon = np.arctan2(xu, yu)
    Pu = (R + zg) * np.array([np.cos(np.radians(lat)) * np.cos(lon),
                              np.cos(np.radians(lat)) * np.sin(lon), np.sin(np.radians(lat))])
    Pu_l = np.array([Pu[1], Pu[0], -Pu[2]])
    Ps_l = np.stack([pos[..., 1], pos[..., 0], -pos[..., 2]], axis=-1)
    rel = Ps_l - Pu_l
    e = rel @ e_l; n = rel @ n_l; u = rel @ u_l
    az = np.degrees(np.arctan2(e, n)) % 360.0
    el = np.degrees(np.arcsin(np.clip(u / np.linalg.norm(rel, axis=-1), -1, 1)))
    return az, el


def draw_tracks(arr, az_all, el_all):
    """在柱面全景天空叠画 8 星可见轨迹（仅画地形地平线以上部分）"""
    pil = Image.fromarray(arr).convert('RGBA')
    ov = Image.new('RGBA', pil.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    for j in range(az_all.shape[1]):
        az = az_all[:, j]; el = el_all[:, j]
        vis = el > horizon_at(az) + 0.15
        x = ((az + 180.0) % 360.0) / 360.0 * EW
        y = (S_EL_TOP - el) * PX_PER_DEG
        col = SAT_COLORS[j % len(SAT_COLORS)] + (245,)
        for i in range(len(az) - 1):
            if vis[i] and vis[i + 1] and abs(x[i + 1] - x[i]) < EW / 2:
                dr.line([x[i], y[i], x[i + 1], y[i + 1]], fill=col, width=5)
    pil = Image.alpha_composite(pil, ov).convert('RGB')
    return np.asarray(pil)


def render_source_pano():
    H, ROW0, COL0, OFF, PIX = load_terrain()
    nr, nc = H.shape
    xu, yu, e_l, n_l, u_l = build_basis()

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

    gcol = np.gradient(H, axis=1) / PIX
    grow = np.gradient(H, axis=0) / PIX
    nxg = -gcol; nyg = grow; nzg = np.ones_like(H)
    nrm = np.sqrt(nxg ** 2 + nyg ** 2 + nzg ** 2)
    nxg /= nrm; nyg /= nrm; nzg /= nrm
    nxg = uniform_filter(nxg, 3); nyg = uniform_filter(nyg, 3); nzg = uniform_filter(nzg, 3)
    nrm = np.sqrt(nxg ** 2 + nyg ** 2 + nzg ** 2)
    nxg /= nrm; nyg /= nrm; nzg /= nrm
    z0 = float(sample(H, np.array([xu], np.float32), np.array([yu], np.float32))[0][0]) + EYE_KM

    t0 = time.time()
    az = np.radians(np.linspace(-180.0, 180.0, EW, endpoint=False))
    el = np.radians(np.linspace(S_EL_TOP, S_EL_BOT, EH))
    AZ, EL = np.meshgrid(az, el)
    sx = np.cos(EL) * np.sin(AZ); sy = np.cos(EL) * np.cos(AZ); sz = np.sin(EL)
    dx = (sx * e_l[0] + sy * n_l[0] + sz * u_l[0]).astype(np.float32).ravel()
    dy = (sx * e_l[1] + sy * n_l[1] + sz * u_l[1]).astype(np.float32).ravel()
    dz = (sx * e_l[2] + sy * n_l[2] + sz * u_l[2]).astype(np.float32).ravel()
    el_deg = np.degrees(EL).ravel()
    dh = np.hypot(dx, dy)
    ux = dx / np.maximum(dh, 1e-6); uy = dy / np.maximum(dh, 1e-6); slope = dz / np.maximum(dh, 1e-6)
    N = EW * EH
    hit = np.zeros(N, bool)
    sky_quick = el_deg > 24.5                      # 全局地形地平线最大 23.0°，此仰角以上必为天空
    idx = np.flatnonzero(~sky_quick)
    s = np.full(N, 0.0005, np.float32)
    lo_a = np.zeros(N, np.float32); hi_a = np.zeros(N, np.float32)
    for it in range(280):
        if idx.size == 0:
            break
        s_prev = s[idx]
        s_i = s_prev * 1.05
        s[idx] = s_i
        x = xu + ux[idx] * s_i; y = yu + uy[idx] * s_i; z = z0 + slope[idx] * s_i
        hs, valid = sample(H, x, y)
        is_hit = valid & (z < hs)
        is_sky = (~valid) | (z > 2.05) | (s_i > 22.0)
        hh = idx[is_hit]
        hit[hh] = True
        lo_a[hh] = s_prev[is_hit]; hi_a[hh] = s_i[is_hit]
        idx = idx[(~is_hit) & (~is_sky)]
    # 命中区间二分细化
    hh = np.flatnonzero(hit)
    lo = lo_a[hh]; hi = hi_a[hh]
    for _ in range(9):
        mid = (lo + hi) * 0.5
        hm, _ = sample(H, xu + ux[hh] * mid, yu + uy[hh] * mid)
        under = (z0 + slope[hh] * mid) < hm
        hi = np.where(under, mid, hi); lo = np.where(under, lo, mid)
    t_hit = np.zeros(N, np.float32); t_hit[hh] = (lo + hi) * 0.5
    print('march done: hit %.1f%%, %.1fs' % (hit.mean() * 100, time.time() - t0))

    img = np.zeros((N, 3), np.float32)
    sky = ~hit
    vfrac = np.linspace(0, 1, EH)[:, None].repeat(EW, 1).ravel()
    skycol = np.stack([0.004 + 0.004 * vfrac, 0.006 + 0.006 * vfrac, 0.014 + 0.016 * vfrac], axis=1)
    img[sky] = skycol[sky].astype(np.float32)
    rng = np.random.default_rng(11)
    ns = 6000
    ys = rng.integers(0, EH, ns); xs = rng.integers(0, EW, ns); br = rng.uniform(0.2, 1.0, ns) ** 2.5
    for xx, yy, bb in zip(xs, ys, br):
        p = yy * EW + xx
        if sky[p]:
            img[p] = np.maximum(img[p], np.array([bb, bb, bb * 1.05], np.float32))
    ph = hh
    x = xu + ux[ph] * t_hit[ph]; y = yu + uy[ph] * t_hit[ph]
    nx, _ = sample(nxg, x, y); ny, _ = sample(nyg, x, y); nz, _ = sample(nzg, x, y)
    saz, sel = np.radians(215.0), np.radians(16.0)
    L = np.cos(sel) * (np.sin(saz) * e_l + np.cos(saz) * n_l) + np.sin(sel) * u_l
    L = L / np.linalg.norm(L)
    diff = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
    fill = np.clip(nx * (-dx[ph]) + ny * (-dy[ph]) + nz * (-dz[ph]), 0, 1)
    dist = t_hit[ph]
    att = 1.0 / (1.0 + (dist / 14.0) ** 1.15) * 0.55 + 0.45
    lum = 0.14 + (0.68 * diff + 0.42 * fill) * att
    base = np.array([0.49, 0.485, 0.475], np.float32)
    img[ph] = np.clip(lum[:, None] * base[None, :], 0, 1)
    arr = (np.clip(img, 0, 1).reshape(EH, EW, 3) ** (1 / 2.2) * 255).astype(np.uint8)
    print('pano rendered: %.1fs total' % (time.time() - t0))
    return arr


# ---------- 广角镜头投影 ----------
_, _, E_L, N_L, U_L = build_basis()
_f = (VW / 2) / np.tan(np.radians(HFOV / 2))
_TX = np.tan(np.radians(HFOV / 2)); _TY = _TX * VH / VW
_uu = ((np.arange(VW) + 0.5) / VW * 2 - 1).astype(np.float32)
_vv = (1 - (np.arange(VH) + 0.5) / VH * 2).astype(np.float32)
_U, _V = np.meshgrid(_uu, _vv)
_cam = np.stack([_U * _TX, _V * _TY, np.ones_like(_U)], axis=-1).reshape(-1, 3)
_cam = _cam / np.linalg.norm(_cam, axis=1, keepdims=True)
_cam = _cam.astype(np.float32)


def cam_basis(az_c, el_c):
    az = np.radians(az_c); el = np.radians(el_c)
    fwd = np.cos(el) * (np.sin(az) * E_L + np.cos(az) * N_L) + np.sin(el) * U_L
    right = np.cos(az) * E_L - np.sin(az) * N_L
    upv = -np.sin(el) * (np.sin(az) * E_L + np.cos(az) * N_L) + np.cos(el) * U_L
    return fwd, right, upv


def project(az, el, fwd, right, upv):
    a, e = np.radians(az), np.radians(el)
    d = np.cos(e) * (np.sin(a) * E_L + np.cos(a) * N_L) + np.sin(e) * U_L
    zc = d @ fwd
    if zc <= 1e-3:
        return None
    u = (d @ right) / zc / _TX
    v = (d @ upv) / zc / _TY
    return (u + 1) / 2 * VW, (1 - v) / 2 * VH


F_TITLE = ImageFont.truetype(r'C:/Windows/Fonts/msyhbd.ttc', 34)
F_LAB = ImageFont.truetype(r'C:/Windows/Fonts/msyh.ttc', 25)
F_S = ImageFont.truetype(r'C:/Windows/Fonts/msyh.ttc', 22)
F_G = ImageFont.truetype(r'C:/Windows/Fonts/msyh.ttc', 20)
RED = (235, 72, 60); RED_T = (255, 126, 114); PALE = (255, 208, 198)


def _azel_dirs(az, el):
    a = np.radians(az); e = np.radians(el)
    return ((np.cos(e) * np.sin(a))[:, None] * E_L + (np.cos(e) * np.cos(a))[:, None] * N_L +
            np.sin(e)[:, None] * U_L)


def _grid_polylines():
    circles = []
    for elv in (25.0, 30.0, 35.0, 40.0, 45.0):
        az = np.arange(0.0, 360.001, 1.0)
        circles.append((elv, _azel_dirs(az, np.full_like(az, elv))))
    meridians = []
    for a0 in range(0, 360, 30):
        el = np.arange(24.0, 50.01, 0.5)
        meridians.append((a0, _azel_dirs(np.full_like(el, float(a0)), el)))
    return circles, meridians


GRID_CIRCLES, GRID_MERIDIANS = _grid_polylines()


def _proj_arr(P, fwd, right, upv):
    zc = P @ fwd
    zcs = np.where(np.abs(zc) < 1e-6, 1e-6, zc)
    u = (P @ right) / zcs / _TX
    v = (P @ upv) / zcs / _TY
    return ((u + 1) / 2 * VW).tolist(), ((1 - v) / 2 * VH).tolist(), zc.tolist()


def draw_sky_grid(dr, fwd, right, upv):
    """天球地平坐标网格：仰角圈 25°–45°（每 5°）+ 方位线每 30°"""
    for elv, P in GRID_CIRCLES:
        xs, ys, zc = _proj_arr(P, fwd, right, upv)
        major = elv in (30.0, 40.0)
        col = (122, 140, 162) if major else (88, 102, 124)
        w = 2 if major else 1
        for i in range(len(P) - 1):
            if zc[i] <= 0.05 or zc[i + 1] <= 0.05:
                continue
            x1, y1, x2, y2 = xs[i], ys[i], xs[i + 1], ys[i + 1]
            if max(x1, x2) < -20 or min(x1, x2) > VW + 20 or max(y1, y2) < -20 or min(y1, y2) > VH + 20:
                continue
            dr.line([x1, y1, x2, y2], fill=col, width=w)
    for a0, P in GRID_MERIDIANS:
        xs, ys, zc = _proj_arr(P, fwd, right, upv)
        major = a0 % 90 == 0
        col = (112, 130, 152) if major else (86, 100, 122)
        w = 2 if major else 1
        for i in range(len(P) - 1):
            if zc[i] <= 0.05 or zc[i + 1] <= 0.05:
                continue
            x1, y1, x2, y2 = xs[i], ys[i], xs[i + 1], ys[i + 1]
            if max(x1, x2) < -20 or min(x1, x2) > VW + 20 or max(y1, y2) < -20 or min(y1, y2) > VH + 20:
                continue
            dr.line([x1, y1, x2, y2], fill=col, width=w)


def annotate_frame(im, az_c, el_c, sat_dots=None):
    dr = ImageDraw.Draw(im)
    fwd, right, upv = cam_basis(az_c, el_c)
    # 天球经纬网格 + 标注
    draw_sky_grid(dr, fwd, right, upv)
    for elv in (30.0, 40.0):
        for a0 in (60.0, 150.0, 240.0, 330.0):
            ps = project(a0, elv + 0.9, fwd, right, upv)
            if ps and 20 <= ps[0] <= VW - 40 and 26 <= ps[1] <= VH - 10:
                dr.text((ps[0] + 4, ps[1] - 24), '%d°' % elv, font=F_G, fill=(150, 168, 190))
    for a0, _ in GRID_MERIDIANS:
        if min(min((a0 - b[1]) % 360.0, (b[1] - a0) % 360.0) for b in beacons) < 12.0:
            continue
        ps = project(float(a0), 24.5, fwd, right, upv)
        if ps and 20 <= ps[0] <= VW - 50 and 26 <= ps[1] <= VH - 10:
            dr.text((ps[0] + 4, ps[1] - 26), '%d°' % a0, font=F_G, fill=(138, 156, 180))
    # 信标
    for name, az, el in beacons:
        p = project(az, el, fwd, right, upv)
        if p is None:
            continue
        bx, by = p
        if not (-20 <= bx <= VW + 20 and -20 <= by <= VH + 20):
            continue
        r = 9
        dr.ellipse([bx - r, by - r, bx + r, by + r], fill=RED, outline=(255, 255, 255), width=2)
        tx = min(max(bx - 145, 12), VW - 330)
        if by - 122 >= 8:
            dr.line([bx, by - r, bx, by - 42], fill=RED_T, width=3)
            ty = by - 122
        else:
            ty = by + 34
        dr.text((tx, ty), '%s 信标' % name, font=F_TITLE, fill=RED_T)
        dr.text((tx, ty + 42), '坑缘  az %.0f°  仰角 %.1f°' % (az, el), font=F_LAB, fill=PALE)
    # 地形地平线引线标注
    p1 = project(34.0, 21.8, fwd, right, upv)
    p2 = project(32.0, 28.5, fwd, right, upv)
    if p1 and p2 and -200 <= p1[0] <= VW + 200 and -50 <= p1[1] <= VH + 50 and -200 <= p2[0] <= VW + 200:
        htxt = '真实地形地平线 20.1°–22.9°'
        tw = dr.textlength(htxt, font=F_LAB)
        x0 = min(max(p2[0] - tw, 12), VW - tw - 12)
        dr.line([p1[0], p1[1], x0 + tw - 12, p2[1] + 32], fill=(255, 255, 255), width=2)
        dr.text((x0, p2[1]), htxt, font=F_LAB, fill=(255, 255, 255))
    # 天顶帽标注
    p3 = project(11.0, 41.0, fwd, right, upv)
    if p3 and -50 <= p3[0] <= VW and 0 <= p3[1] <= VH:
        stxt = '天空仅剩天顶帽（仰角 > 21°）'
        tw = dr.textlength(stxt, font=F_LAB)
        x0 = min(max(p3[0] - tw / 2, 12), VW - tw - 12)
        dr.text((x0, p3[1]), stxt, font=F_LAB, fill=(210, 220, 238))
    # ELFO 8 星轨迹标注
    p4 = project(213.0, 38.5, fwd, right, upv)
    if p4 and -50 <= p4[0] <= VW and 0 <= p4[1] <= VH:
        ttxt = 'ELFO 8 星 24 h 可见轨迹'
        tw = dr.textlength(ttxt, font=F_LAB)
        x0 = min(max(p4[0] - tw / 2, 12), VW - tw - 12)
        dr.text((x0, p4[1]), ttxt, font=F_LAB, fill=(255, 214, 150))
    # 动态卫星点（随时间沿轨迹运动）
    if sat_dots:
        for saz, sel, scol in sat_dots:
            ps = project(saz, sel, fwd, right, upv)
            if ps is None:
                continue
            px, py = ps
            if 6 <= px <= VW - 6 and 6 <= py <= VH - 6:
                dr.ellipse([px - 10, py - 10, px + 10, py + 10], outline=(255, 255, 255), width=2)
                dr.ellipse([px - 6, py - 6, px + 6, py + 6], fill=scol)
    # 固定角注 + 航向
    dr.text((24, VH - 34), 'LOLA LDEM_875S_20M ｜ 坑底 −89.66°S, 129.2°E ｜ 人眼视角 HFOV %d°' % int(HFOV),
            font=F_S, fill=(38, 40, 46))
    dr.text((VW - 168, VH - 34), '航向 %d°' % int(round(az_c % 360)), font=F_S, fill=(38, 40, 46))
    return im


def encode(src, az_all, el_all):
    nframes = int(DUR * FPS)
    ffmpeg = None
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg = 'ffmpeg'
    mp4 = os.path.join(OUT, 'pit_view_pan_loop.mp4')
    cmd = [ffmpeg, '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (VW, VH),
           '-r', str(FPS), '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', '25',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-profile:v', 'high', '-level', '4.0', mp4]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    w_vec = np.stack([E_L, N_L, U_L], axis=1).astype(np.float32)   # 局部 (x,y,z) -> (e,n,u)
    azr, elr = np.radians(az_all), np.radians(el_all)
    V = np.stack([np.cos(elr) * np.sin(azr), np.cos(elr) * np.cos(azr), np.sin(elr)], axis=-1)  # (1440,8,3)
    nS = az_all.shape[1]
    for k in range(nframes):
        az_c = (START_AZ + 360.0 * k / nframes) % 360.0
        fwd, right, upv = cam_basis(az_c, CAM_EL)
        M = np.stack([right, upv, fwd], axis=1).astype(np.float32)   # (3,3)
        wdir = _cam @ M.T                       # 世界局部 (x,y,z)
        enu = wdir @ w_vec                      # (e, n, u)
        el = np.degrees(np.arcsin(np.clip(enu[:, 2], -1, 1)))
        az = np.degrees(np.arctan2(enu[:, 0], enu[:, 1])) % 360.0
        mx = (((az + 180.0) % 360.0) / 360.0 * EW).astype(np.float32).reshape(VH, VW)
        my = ((S_EL_TOP - el) * PX_PER_DEG).astype(np.float32).reshape(VH, VW)
        frame = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        # 24 s 视频对应 24 h 星历时间，卫星点沿轨迹运动且首尾无缝
        fi = k / nframes * 1440.0
        i0 = int(fi) % 1440; i1 = (i0 + 1) % 1440; fr = fi - int(fi)
        v = V[i0] * (1 - fr) + V[i1] * fr
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        saz = np.degrees(np.arctan2(v[:, 0], v[:, 1])) % 360.0
        sel = np.degrees(np.arcsin(np.clip(v[:, 2], -1, 1)))
        dots = [(saz[j], sel[j], SAT_COLORS[j % len(SAT_COLORS)]) for j in range(nS)
                if sel[j] > horizon_at(saz[j]) + 0.1]
        pil = annotate_frame(Image.fromarray(frame), az_c, CAM_EL, dots)
        arr = np.asarray(pil)
        p.stdin.write(arr.tobytes())
        if k == 0:
            pil.save(os.path.join(OUT, 'pit_view_poster.png'))
    p.stdin.close(); p.wait()
    print('video saved: %.1f MB, %.1fs' % (os.path.getsize(mp4) / 1e6, time.time() - t0))


if __name__ == '__main__':
    az_all, el_all = elfo_tracks()
    src_file = os.path.join(CACHE, 'src_pano_human.npy')
    if not os.path.exists(src_file):
        arr = render_source_pano()
        arr = draw_tracks(arr, az_all, el_all)
        np.save(src_file, arr)
    else:
        arr = np.load(src_file)
    if '--no-video' not in sys.argv:
        encode(arr, az_all, el_all)
