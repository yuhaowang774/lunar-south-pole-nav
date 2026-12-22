# -*- coding: utf-8 -*-
"""
载波相位 RTK 方案验证（真实 LOLA DEM + GMAT 3 历元 8 星 ELFO + DEM 实测信标）
- 参考站 B1（坑缘 REF）与用户 P1（坑底）同时跟踪公共源（卫星 + 信标）S 频段载波相位
- 双差模型 + LAMBDA 整周模糊度固定；统计固定率、首次固定时间、固定解基线精度
"""
import os, glob, itertools, time
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
OUT = os.path.join(ROOT, 'results')
os.makedirs(OUT, exist_ok=True)

R_MOON = 1737.4
PIX_KM = 0.02
DEM = np.load(os.path.join(DATA, 'dem', 'shackleton_20m.npy'))
META = np.load(os.path.join(DATA, 'dem', 'shackleton_20m_meta.npz'))
H_KM = DEM.astype(np.float32) * 0.5 / 1000.0
ROW0, COL0, OFF = float(META['row0']), float(META['col0']), float(META['offset'])
nr, nc = H_KM.shape
rows = np.arange(nr) + ROW0
cols = np.arange(nc) + COL0
x = (cols - OFF) * PIX_KM
y = (OFF - rows) * PIX_KM
X, Y = np.meshgrid(x, y)
rxy = np.hypot(X, Y)
colat = 2 * np.arctan(rxy / (2 * R_MOON))
LAT = np.degrees(-(np.pi / 2 - colat))
LON = np.degrees(np.arctan2(X, Y)) % 360.0
RAD = R_MOON + H_KM
POS = np.stack([RAD * np.cos(np.radians(LAT)) * np.cos(np.radians(LON)),
                RAD * np.cos(np.radians(LAT)) * np.sin(np.radians(LON)),
                RAD * np.sin(np.radians(LAT))], axis=-1)


def geo_pos(lat, lon, h_km):
    rad = R_MOON + h_km
    la, lo = np.radians(lat), np.radians(lon)
    return np.array([rad * np.cos(la) * np.cos(lo), rad * np.cos(la) * np.sin(lo), rad * np.sin(la)])


def enu_basis(plat, plon):
    la, lo = np.radians(plat), np.radians(plon)
    up = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    east = np.array([-np.sin(lo), np.cos(lo), 0.0])
    north = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
    return east, north, up


def compute_horizon(pos_user, out_deg=0.5):
    D = POS - pos_user
    e, n, u = enu_basis(*uv_latlon(pos_user))
    de, dn, du = D @ e, D @ n, D @ u
    dh = np.hypot(de, dn)
    AZ = np.degrees(np.arctan2(de, dn)) % 360.0
    EL = np.degrees(np.arctan2(du, dh))
    NB = int(round(360.0 / out_deg))
    step = 360.0 / NB
    mask = dh > 0.05
    bins = (AZ[mask] / step).astype(int) % NB
    hor = np.full(NB, -90.0)
    np.maximum.at(hor, bins, EL[mask])
    return hor, step, AZ, EL, dh


def uv_latlon(pos):
    r = np.linalg.norm(pos)
    lat = np.degrees(np.arcsin(pos[2] / r))
    lon = np.degrees(np.arctan2(pos[1], pos[0])) % 360.0
    return lat, lon


def horizon_at(hor, step, az):
    idx = np.floor((np.asarray(az) % 360.0) / step).astype(int) % len(hor)
    return hor[idx]


# ---- 用户 P1（坑底）与 DEM 实测信标（与 postprocess.py 同口径） ----
plat, plon = -89.66, 129.20
pr = 2 * R_MOON * np.tan(np.radians((90 + plat) / 2))
colp = OFF + pr * np.sin(np.radians(plon)) / PIX_KM
rowp = OFF - pr * np.cos(np.radians(plon)) / PIX_KM
ur, uc = int(round(rowp - ROW0)), int(round(colp - COL0))
P_USER = POS[ur, uc]
LAT_U, LON_U, H_U = LAT[ur, uc], LON[ur, uc], H_KM[ur, uc]
hor_u, step_u, AZg, ELg, DHg = compute_horizon(P_USER)
e_u, n_u, u_u = enu_basis(LAT_U, LON_U)


def pick_beacons(n):
    sites = []
    for k in range(n):
        az0 = k * 360.0 / n
        da = (AZg - az0 + 180.0) % 360.0 - 180.0
        cand = (np.abs(da) < 10.0) & (DHg > 5.0) & (DHg < 20.0)
        el2 = np.where(cand, ELg, -999.0)
        idx = np.unravel_index(np.argmax(el2), el2.shape)
        sites.append({
            'az': float(AZg[idx]), 'el': float(ELg[idx]), 'dist_km': float(DHg[idx]),
            'lat': float(LAT[idx]), 'lon': float(LON[idx]), 'h_km': float(H_KM[idx]),
            'pos': POS[idx].copy(),
        })
    return sites


BC6 = pick_beacons(6)
BC3 = pick_beacons(3)
REF = BC6[0]  # B1
P_REF = REF['pos']
LAT_R, LON_R, H_R = REF['lat'], REF['lon'], REF['h_km']
e_r, n_r, u_r = enu_basis(LAT_R, LON_R)
hor_r, step_r, _, _, _ = compute_horizon(P_REF)
BASE = P_USER - P_REF  # 参考站 -> 用户 真基线（月固系）
BASE_ENU = np.array([BASE @ e_r, BASE @ n_r, BASE @ u_r])


def ray_blocked(p0, p1, n=200):
    """DEM 遮挡检查：p0/p1 月固系 km，沿视线采样是否低于地形"""
    for t in np.linspace(0.02, 0.98, n):
        p = p0 + (p1 - p0) * t
        lat, lon = uv_latlon(p)
        r = np.linalg.norm(p) - R_MOON
        row = OFF - (2 * R_MOON * np.tan(np.radians((90 + lat) / 2))) * np.cos(np.radians(lon)) / PIX_KM
        col = OFF + (2 * R_MOON * np.tan(np.radians((90 + lat) / 2))) * np.sin(np.radians(lon)) / PIX_KM
        ri, ci = int(round(row - ROW0)), int(round(col - COL0))
        if 0 <= ri < nr and 0 <= ci < nc:
            if r < H_KM[ri, ci] - 0.0005:
                return True
    return False


print('P1 lat %.4f lon %.4f h %.3f km; REF(B1) lat %.4f lon %.4f h %.3f km; base %.2f km, up %.2f km' % (
    LAT_U, LON_U, H_U, LAT_R, LON_R, H_R, np.linalg.norm(BASE), BASE @ u_r * 1000))
print('REF horizon min/max %.1f/%.1f deg' % (hor_r.min(), hor_r.max()))
print('Beacon visibility from REF (B1) and P1:')
for i, b in enumerate(BC6):
    if i == 0:
        print('  B1 REF')
        continue
    blk = ray_blocked(P_REF, b['pos'])
    u_vec = b['pos'] - P_REF
    el_b = np.degrees(np.arcsin((u_vec @ u_r) / np.linalg.norm(u_vec)))
    az_b = np.degrees(np.arctan2(u_vec @ e_r, u_vec @ n_r)) % 360
    print('  B%d az %.1f el_from_REF %.1f dist %.2f km visible_REF=%s' % (
        i + 1, b['az'], el_b, b['dist_km'], not blk))

# ---- 卫星公共可见性（72 h）----
efiles = sorted(glob.glob(os.path.join(DATA, 'elfo8_moonfixed_60s_ep*.txt')))
EPS = []
for f in efiles:
    df = pd.read_csv(f, sep=r'\s+')
    nT = len(df); nS = (df.shape[1] - 1) // 3
    EPS.append(df.iloc[:, 1:].to_numpy().reshape(nT, nS, 3))

def azel(pos, P0, e, n, u):
    rho = pos - P0
    dist = np.linalg.norm(rho, axis=-1)
    uu = rho / dist[..., None]
    return (np.degrees(np.arctan2(uu @ e, uu @ n)) % 360.0, np.degrees(np.arcsin(np.clip(uu @ u, -1, 1))), dist)

stats = []
for ei, pos in enumerate(EPS):
    azP, elP, dP = azel(pos, P_USER, e_u, n_u, u_u)
    azR, elR, dR = azel(pos, P_REF, e_r, n_r, u_r)
    visP = elP > horizon_at(hor_u, step_u, azP)
    visR = elR > horizon_at(hor_r, step_r, azR)
    common = visP & visR
    stats.append((common.sum(1), visP.sum(1), visR.sum(1)))
    print('ep%d: P1 mean %.2f min %d; REF mean %.2f min %d; common mean %.2f min %d' % (
        ei + 1, visP.sum(1).mean(), visP.sum(1).min(), visR.sum(1).mean(), visR.sum(1).min(),
        common.sum(1).mean(), common.sum(1).min()))
allc = np.concatenate([s[0] for s in stats])
print('72h common sats: mean %.2f, min %d, max %d; frac>=4 %.1f%%, frac>=3 %.1f%%' % (
    allc.mean(), allc.min(), allc.max(), 100 * np.mean(allc >= 4), 100 * np.mean(allc >= 3)))

# =====================================================================
#  载波相位 RTK 仿真验证
# =====================================================================
C_LIGHT = 299792458.0
F1 = 2245e6
F2 = 2492e6
LAM1 = C_LIGHT / F1                  # 0.13355 m
LAM2 = C_LIGHT / F2                  # 0.12030 m
LAM_WL = C_LIGHT / (F2 - F1)         # 宽巷 1.214 m
rng = np.random.default_rng(20261221)

# 误差模型假设
ERR_SAT_EPH = 10.0                   # 广播星历误差（3D，m）
ERR_BCN_COORD = 0.015                 # 信标坐标标定残差（3D，m，升级后 2 cm）
CAR_MP_SAT, CAR_MP_BCN = 0.005, 0.008  # 载波多径静态偏差（m）
CAR_NOISE = 0.0005                   # 载波相位白噪声（m）
CODE_MP_SAT, CODE_MP_BCN = 0.08, 0.035  # 码多径静态偏差（m，升级后抗多径天线/载波平滑）
CODE_NOISE_SAT, CODE_NOISE_BCN = 0.08, 0.03  # 码白噪声（m）
SIG_PHASE_W = 0.003                  # 相位观测权重用 σ（m）
SIG_CODE_SAT_W, SIG_CODE_BCN_W = 0.09, 0.04  # 码权重用 σ（m）
RATIO_THRES = 3.0
RESID_THRES = 0.015                  # 固定后相位残差 RMS 上限（m）
DEBUG = False

# 注册（广播/标定）坐标误差：卫星固定 10 m 随机向量，信标 2 cm 随机向量，B1/REF 精确
BHAT6 = BC6
REF = BHAT6[0]
assert abs(BC3[0]['az'] - BHAT6[0]['az']) < 1e-6
SAT_ERR = rng.normal(size=(8, 3))
SAT_ERR = SAT_ERR / np.linalg.norm(SAT_ERR, axis=1, keepdims=True) * (ERR_SAT_EPH / 1000.0)  # km
BCN_ERR = {}
for k, b in enumerate(BHAT6):
    v = rng.normal(size=3)
    v = v / np.linalg.norm(v) * (0.0 if k == 0 else ERR_BCN_COORD / 1000.0)  # km
    BCN_ERR[k] = v

BEACON_SETS = {'3beacons': [0, 1, 2], '6beacons': [0, 1, 2, 3, 4, 5]}
# 3beacons 对应 BC3 = [az350(REF), az129.6, az230.4]；6beacons 为 BHAT6（含 REF）
assert abs(BC3[1]['az'] - BHAT6[2]['az']) < 1e-6 and abs(BC3[2]['az'] - BHAT6[4]['az']) < 1e-6
BEACON_SETS['3beacons'] = [0, 2, 4]  # 在 BHAT6 顺序中的索引（REF, B2, B3）

# 为每个源（卫星 0-7 + 信标 0-5）预生成两接收机静态多径
MP_L = {}
MP_P = {}
MP_L2 = {}
MP_P2 = {}
for j in range(8):
    for r in ('u', 'b'):
        MP_L[(r, 's', j)] = rng.normal(0, CAR_MP_SAT)
        MP_P[(r, 's', j)] = rng.normal(0, CODE_MP_SAT)
        MP_L2[(r, 's', j)] = rng.normal(0, CAR_MP_SAT)
        MP_P2[(r, 's', j)] = rng.normal(0, CODE_MP_SAT)
for j in range(6):
    for r in ('u', 'b'):
        if r == 'b' and j == 0:
            MP_L[(r, 'b', j)] = 0.0   # REF 自身虚拟观测无误差
            MP_P[(r, 'b', j)] = 0.0
            MP_L2[(r, 'b', j)] = 0.0
            MP_P2[(r, 'b', j)] = 0.0
        else:
            MP_L[(r, 'b', j)] = rng.normal(0, CAR_MP_BCN)
            MP_P[(r, 'b', j)] = rng.normal(0, CODE_MP_BCN)
            MP_L2[(r, 'b', j)] = rng.normal(0, CAR_MP_BCN)
            MP_P2[(r, 'b', j)] = rng.normal(0, CODE_MP_BCN)

P_U = P_USER.copy()
P_B = P_REF.copy()


def bcn_pos(k):
    return BHAT6[k]['pos']


def lambda_search(R, y, node_cap=600000):
    """最小化 ||R z - y||, R 上三角, z 整数；返回 (best_z, best_f, second_f, nodes)"""
    n = len(y)
    # 初始候选：从最后一行向前取整（bootstrap）
    z0 = np.zeros(n, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        s = y[i] - float(R[i, i + 1:] @ z0[i + 1:]) if i + 1 < n else y[i]
        z0[i] = int(np.round(s / R[i, i]))
    r0 = R @ z0 - y
    f0 = float(r0 @ r0)
    best_f = [f0]
    best_z = [z0.copy()]
    second_f = [max(f0 * 9.0, 1e-12)]   # 搜索半径上界，找到更小次优则更新
    nodes = [0]
    z = np.zeros(n, dtype=np.int64)

    def rec(i, cost):
        nodes[0] += 1
        if nodes[0] > node_cap:
            return
        if cost >= second_f[0]:
            return
        if i < 0:
            if cost < best_f[0] - 1e-12:
                second_f[0] = best_f[0]
                best_f[0] = cost
                best_z[0] = z.copy()
            elif cost > best_f[0] + 1e-12 and cost < second_f[0] - 1e-15:
                second_f[0] = cost
            return
        s = y[i] - float(R[i, i + 1:] @ z[i + 1:]) if i + 1 < n else y[i]
        rii = R[i, i]
        t = s / rii
        rmax = np.sqrt(max(second_f[0] - cost, 0.0)) / abs(rii)
        k0 = int(np.round(t))
        # 由近到远枚举整数
        cand = [k0]
        m = 1
        while m <= rmax + 1 and m < 80:
            cand.append(k0 + m)
            cand.append(k0 - m)
            m += 1
        for zi in cand:
            if abs(zi - t) > rmax:
                continue
            d = rii * zi - s
            c2 = cost + d * d
            if c2 >= second_f[0]:
                continue
            z[i] = zi
            rec(i - 1, c2)
        return

    rec(n - 1, 0.0)
    # 若搜索未找到不同于 z0 的次优解，second_f 保持为初值上界（ratio 视为很大）
    return best_z[0], best_f[0], second_f[0], nodes[0]


def lambda_decorrelate(a, Q):
    """整周模糊度去相关（整数 Gauss 列变换）+ ILS 搜索；返回 (fixed_z, ratio)"""
    n = len(a)
    Q = 0.5 * (Q + Q.T)
    try:
        Lc = np.linalg.cholesky(np.linalg.inv(Q))
    except np.linalg.LinAlgError:
        return None, 0.0
    R0 = Lc.T.copy()              # Q^-1 = R0^T R0, R0 上三角
    R = R0.copy()
    Z = np.eye(n, dtype=np.int64)
    for _ in range(60):
        changed = False
        for i in range(n - 1, -1, -1):
            if abs(R[i, i]) < 1e-12:
                continue
            for j in range(i + 1, n):
                mu = int(np.round(R[i, j] / R[i, i]))
                if mu != 0:
                    R[:, j] -= mu * R[:, i]
                    Z[:, j] -= mu * Z[:, i]
                    changed = True
        if not changed:
            break
    y = R0 @ a                    # 目标函数 = ||R0(z-a)|| = ||R z' - y||, z = Z z'
    zp, f1, f2, nodes = lambda_search(R, y)
    if zp is None:
        return None, 0.0
    zfix = Z @ zp
    ratio = f2 / f1 if f1 > 1e-15 else (1e9 if f2 > 0 else 0.0)
    return zfix, float(ratio)


def solve_window(obs_phase, obs_code, A_dr, lam, sig_code):
    """单频 WLS+LAMBDA 固定（输入为窗口内各历元 DD 向量）"""
    # 组合所有历元
    Wn = obs_phase.shape[0]
    k = obs_phase.shape[1]
    rows = []
    ys = []
    ws = []
    for t in range(Wn):
        for q in range(k):
            row = np.zeros(3 + k)
            row[:3] = A_dr[t, q]
            row[3 + q] = lam
            rows.append(row); ys.append(obs_phase[t, q]); ws.append(1.0 / SIG_PHASE_W ** 2)
            rowc = np.zeros(3 + k)
            rowc[:3] = A_dr[t, q]
            rows.append(rowc); ys.append(obs_code[t, q]); ws.append(1.0 / sig_code[q] ** 2)
    A = np.array(rows); y = np.array(ys); w = np.array(ws)
    if DEBUG:
        print('   y_phase max %.4f m, y_code max %.4f m, A_dr max %.6f' % (
            np.max(np.abs(obs_phase)), np.max(np.abs(obs_code)), np.max(np.abs(A_dr))))
        print('   obs_phase[0] m:', np.round(obs_phase[0], 4))
        print('   obs_code[0] m:', np.round(obs_code[0], 3))
    wn = w / np.max(w)

    def wls(Amat, yvec, wvec):
        Aw = Amat * np.sqrt(wvec)[:, None]
        yw = yvec * np.sqrt(wvec)
        U, s, Vt = np.linalg.svd(Aw, full_matrices=False)
        keep = s > s[0] * 1e-11
        x_ = Vt[keep].T @ ((U[:, keep].T @ yw) / s[keep])
        Q_ = (Vt[keep].T / s[keep]) @ Vt[keep]
        return x_, Q_

    x, Q = wls(A, y, wn)
    Qa = 0.5 * (Q[3:, 3:] + Q[3:, 3:].T)
    ahat = x[3:]
    zfix, ratio = lambda_decorrelate(ahat, Qa)
    if zfix is None:
        return None
    # 固定模糊度后的最小二乘解
    y_adj = y - A[:, 3:] @ zfix
    Ac = A[:, :3]
    xf, Qf = wls(Ac, y_adj, wn)
    # 相位残差 RMS
    res_p = y[0::2] - A[0::2, :3] @ xf - lam * (A[0::2, 3:] @ zfix)
    res_rms = float(np.sqrt(np.mean(res_p ** 2)))
    return {'x': x[:3], 'xf': xf, 'ratio': ratio, 'res_rms': res_rms, 'fixed': zfix,
            'ahat': ahat, 'astd': np.sqrt(np.maximum(np.diag(Qa), 0))}


def wls_svd(Amat, yvec, wvec):
    wn = wvec / np.max(wvec)
    Aw = Amat * np.sqrt(wn)[:, None]
    yw = yvec * np.sqrt(wn)
    U, s, Vt = np.linalg.svd(Aw, full_matrices=False)
    keep = s > s[0] * 1e-11
    x_ = Vt[keep].T @ ((U[:, keep].T @ yw) / s[keep])
    Q_ = (Vt[keep].T / s[keep]) @ Vt[keep]
    return x_, Q_


def solve_dual(obsL1, obsP1, obsL2, obsP2, A_dr, lam1, lam2, sig_code):
    """双频：先 MW 宽巷固定，再联合 L1/L2/码解算 L1 模糊度（LAMBDA）"""
    Wn, k = obsL1.shape
    Pwl = (F1 * obsP1 + F2 * obsP2) / (F1 + F2)
    nwl_ep = (obsL1 / lam1 - obsL2 / lam2) - Pwl / LAM_WL
    nwl_mean = nwl_ep.mean(0)
    nwl_std = nwl_ep.std(0)
    nwl_int = np.round(nwl_mean).astype(np.int64)
    wl_ok = bool(np.all(np.abs(nwl_mean - nwl_int) < 0.35) and np.all(nwl_std < 0.12))
    if not wl_ok:
        return {'wl_ok': False}
    rows = []; ys = []; ws = []
    for t in range(Wn):
        for q in range(k):
            # L1 相位
            row = np.zeros(3 + k); row[:3] = A_dr[t, q]; row[3 + q] = lam1
            rows.append(row); ys.append(obsL1[t, q]); ws.append(1.0 / SIG_PHASE_W ** 2)
            # L2 相位（加 lam2*NWL 移到 N1 同变量）
            row = np.zeros(3 + k); row[:3] = A_dr[t, q]; row[3 + q] = lam2
            rows.append(row); ys.append(obsL2[t, q] + lam2 * nwl_int[q]); ws.append(1.0 / SIG_PHASE_W ** 2)
            # 码 P1 / P2
            for Pobs in (obsP1[t, q], obsP2[t, q]):
                rowc = np.zeros(3 + k); rowc[:3] = A_dr[t, q]
                rows.append(rowc); ys.append(Pobs); ws.append(1.0 / sig_code[q] ** 2)
    A = np.array(rows); y = np.array(ys); w = np.array(ws)
    x, Q = wls_svd(A, y, w)
    Qa = 0.5 * (Q[3:, 3:] + Q[3:, 3:].T)
    ahat = x[3:]
    zfix, ratio = lambda_decorrelate(ahat, Qa)
    if zfix is None:
        return {'wl_ok': True, 'ratio': 0.0, 'fixed': False}
    # 固定 N1 后用全部观测解基线
    y_adj = y.copy()
    # 相位行（前 2k 行每历元: q*4? 构造顺序：每 t,q 4 行 [L1,L2,P1,P2]）
    for t in range(Wn):
        for q in range(k):
            base = (t * k + q) * 4
            y_adj[base] -= lam1 * zfix[q]
            y_adj[base + 1] -= lam2 * zfix[q]
    Ac = A[:, :3]
    xf, Qf = wls_svd(Ac, y_adj, w)
    res_p = []
    for t in range(Wn):
        for q in range(k):
            base = (t * k + q) * 4
            res_p.append(y_adj[base] - A_dr[t, q] @ xf)
            res_p.append(y_adj[base + 1] - A_dr[t, q] @ xf)
    res_rms = float(np.sqrt(np.mean(np.array(res_p) ** 2)))
    return {'wl_ok': True, 'ratio': ratio, 'res_rms': res_rms, 'xf': xf, 'fixed': zfix,
            'ahat': ahat, 'astd': np.sqrt(np.maximum(np.diag(Qa), 0))}


def run_rtk_sim(beacon_keys, W, stride=10, max_windows=None, dual=False):
    """beacon_keys: BHAT6 索引列表；W: 窗口历元数；stride: 起点步长；dual: 双频 S1+S2"""
    e_r2, n_r2, u_r2 = e_r, n_r, u_r
    results = []
    wl_fail = 0
    for ei, pos_truth in enumerate(EPS):
        nT = pos_truth.shape[0]
        azP, elP, dP = azel(pos_truth, P_U, e_u, n_u, u_u)
        azR, elR, dR = azel(pos_truth, P_B, e_r, n_r, u_r)
        visP = elP > horizon_at(hor_u, step_u, azP)
        visR = elR > horizon_at(hor_r, step_r, azR)
        common_sat = visP & visR
        for start in range(0, nT - W + 1, stride):
            if max_windows is not None and len(results) >= max_windows:
                break
            seg = common_sat[start:start + W]
            if not np.all(seg == seg[0]):
                continue
            sat_idx = np.flatnonzero(seg[0])
            if len(sat_idx) < 2:
                continue
            srcs = [('s', int(j)) for j in sat_idx]
            for bk in beacon_keys:
                srcs.append(('b', int(bk)))
            m = len(srcs); k_dd = m - 1
            ref_i = next(i for i, (t, _) in enumerate(srcs) if t == 'b')
            obsL1 = np.zeros((W, k_dd)); obsP1 = np.zeros((W, k_dd))
            obsL2 = np.zeros((W, k_dd)); obsP2 = np.zeros((W, k_dd))
            drs = np.zeros((W, k_dd, 3))
            for tt in range(W):
                t = start + tt
                St = np.empty((m, 3)); Sr = np.empty((m, 3))
                for si, (typ, idx) in enumerate(srcs):
                    if typ == 's':
                        St[si] = pos_truth[t, idx]
                        Sr[si] = pos_truth[t, idx] + SAT_ERR[idx]
                    else:
                        St[si] = bcn_pos(idx)
                        Sr[si] = bcn_pos(idx) + BCN_ERR[idx]
                ru_t = np.linalg.norm(St - P_U, axis=1) * 1000.0
                rb_t = np.linalg.norm(St - P_B, axis=1) * 1000.0
                ru_r = np.linalg.norm(Sr - P_U, axis=1) * 1000.0
                rb_r = np.linalg.norm(Sr - P_B, axis=1) * 1000.0
                L1u = np.zeros(m); L1b = np.zeros(m); P1u = np.zeros(m); P1b = np.zeros(m)
                L2u = np.zeros(m); L2b = np.zeros(m); P2u = np.zeros(m); P2b = np.zeros(m)
                for si, (typ, idx) in enumerate(srcs):
                    if typ == 's':
                        m1u, m1b = MP_L[('u', 's', idx)], MP_L[('b', 's', idx)]
                        m2u, m2b = MP_L2[('u', 's', idx)], MP_L2[('b', 's', idx)]
                        p1u, p1b = MP_P[('u', 's', idx)], MP_P[('b', 's', idx)]
                        p2u, p2b = MP_P2[('u', 's', idx)], MP_P2[('b', 's', idx)]
                        npu, npb = CODE_NOISE_SAT, CODE_NOISE_SAT
                    else:
                        m1u, m1b = MP_L[('u', 'b', idx)], MP_L[('b', 'b', idx)]
                        m2u, m2b = MP_L2[('u', 'b', idx)], MP_L2[('b', 'b', idx)]
                        p1u, p1b = MP_P[('u', 'b', idx)], MP_P[('b', 'b', idx)]
                        p2u, p2b = MP_P2[('u', 'b', idx)], MP_P2[('b', 'b', idx)]
                        npu, npb = CODE_NOISE_BCN, CODE_NOISE_BCN
                    if si == ref_i:
                        L1u[si] = ru_t[si] + m1u + rng.normal(0, CAR_NOISE)
                        P1u[si] = ru_t[si] + p1u + rng.normal(0, npu)
                        L2u[si] = ru_t[si] + m2u + rng.normal(0, CAR_NOISE)
                        P2u[si] = ru_t[si] + p2u + rng.normal(0, npu)
                        # REF 对自身信标虚拟观测 = 0
                    else:
                        L1u[si] = ru_t[si] + m1u + rng.normal(0, CAR_NOISE)
                        L1b[si] = rb_t[si] + m1b + rng.normal(0, CAR_NOISE)
                        P1u[si] = ru_t[si] + p1u + rng.normal(0, npu)
                        P1b[si] = rb_t[si] + p1b + rng.normal(0, npb)
                        L2u[si] = ru_t[si] + m2u + rng.normal(0, CAR_NOISE)
                        L2b[si] = rb_t[si] + m2b + rng.normal(0, CAR_NOISE)
                        P2u[si] = ru_t[si] + p2u + rng.normal(0, npu)
                        P2b[si] = rb_t[si] + p2b + rng.normal(0, npb)
                L1dd = (L1u - L1b) - (L1u[ref_i] - L1b[ref_i])
                P1dd = (P1u - P1b) - (P1u[ref_i] - P1b[ref_i])
                L2dd = (L2u - L2b) - (L2u[ref_i] - L2b[ref_i])
                P2dd = (P2u - P2b) - (P2u[ref_i] - P2b[ref_i])
                gr = (ru_r - rb_r) - (ru_r[ref_i] - rb_r[ref_i])
                e_u_vec = (St - P_U) / np.linalg.norm(St - P_U, axis=1, keepdims=True)
                dr_all = -(e_u_vec - e_u_vec[ref_i])
                for q in range(k_dd):
                    si = q if q < ref_i else q + 1
                    obsL1[tt, q] = L1dd[si] - gr[si]
                    obsP1[tt, q] = P1dd[si] - gr[si]
                    obsL2[tt, q] = L2dd[si] - gr[si]
                    obsP2[tt, q] = P2dd[si] - gr[si]
                    drs[tt, q] = dr_all[si]
            sig_code = np.array([SIG_CODE_BCN_W if srcs[q if q < ref_i else q + 1][0] == 'b'
                                 else SIG_CODE_SAT_W for q in range(k_dd)])
            if dual:
                out = solve_dual(obsL1, obsP1, obsL2, obsP2, drs, LAM1, LAM2, sig_code)
                if out is None or not out.get('wl_ok', False):
                    wl_fail += 1
                    results.append({'ok': False, 'wl_ok': False})
                    continue
            else:
                out = solve_window(obsL1, obsP1, drs, LAM1, sig_code)
                if out is None:
                    results.append(None)
                    continue
            if DEBUG and len(results) < 4:
                print('  dbg win', len(results), 'k=%d' % k_dd, 'srcs', srcs,
                      'ratio %.2f' % out['ratio'], 'res_rms %.4f' % out.get('res_rms', -1),
                      'zfix', out.get('fixed', None), 'wl_ok', out.get('wl_ok'))
                if 'ahat' in out:
                    print('   ahat', np.round(out['ahat'], 2), 'astd', np.round(out['astd'], 2))
            res_rms = out.get('res_rms', np.nan)
            ratio = out.get('ratio', 0.0)
            if ratio > RATIO_THRES and res_rms < RESID_THRES:
                err_enu = np.array([out['xf'] @ e_r2, out['xf'] @ n_r2, out['xf'] @ u_r2]) * 100.0
                results.append({'ok': True, 'h': float(np.hypot(err_enu[0], err_enu[1])),
                                'v': abs(float(err_enu[2])), 'd3': float(np.linalg.norm(out['xf']) * 100.0),
                                'ratio': ratio, 'res': res_rms, 'wl_ok': out.get('wl_ok', True)})
            else:
                results.append({'ok': False, 'ratio': ratio, 'res': res_rms, 'wl_ok': out.get('wl_ok', True)})
    ok = [r for r in results if r and r.get('ok')]
    n_tot = len(results); n_ok = len(ok)
    tag = '双频' if dual else '单频S1'
    wl_fail = sum(1 for r in results if r and r.get('wl_ok', True) is False)
    ratio_fail = sum(1 for r in results if r and r.get('wl_ok', True) and not r.get('ok') and r.get('ratio', 0) <= RATIO_THRES)
    res_fail = sum(1 for r in results if r and r.get('wl_ok', True) and not r.get('ok') and r.get('ratio', 0) > RATIO_THRES)
    print('\n[%s %s] W=%d min: windows=%d, fixed=%d (%.1f%%) | WL未固定=%d, ratio<=%.1f=%d, res>%.0fmm=%d' % (
        tag, '+'.join(str(x) for x in beacon_keys), W, n_tot, n_ok, 100.0 * n_ok / max(n_tot, 1),
        wl_fail, RATIO_THRES, ratio_fail, RESID_THRES * 1000, res_fail))
    if ok:
        h = np.array([r['h'] for r in ok]); v = np.array([r['v'] for r in ok]); d3 = np.array([r['d3'] for r in ok])
        print('   fixed RMS: H=%.1f cm, V=%.1f cm, 3D=%.1f cm; median 3D=%.1f cm; P95 3D=%.1f cm; max=%.1f cm; ratio_med=%.1f' % (
            np.sqrt(np.mean(h ** 2)), np.sqrt(np.mean(v ** 2)), np.sqrt(np.mean(d3 ** 2)), np.median(d3),
            np.percentile(d3, 95), np.max(d3), np.median([r['ratio'] for r in ok])))
    return results


if __name__ == '__main__':
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else 'probe'
    if mode == 'debug':
        DEBUG = True
        run_rtk_sim(BEACON_SETS['3beacons'], W=5, stride=20, max_windows=4)
    elif mode == 'debug6':
        DEBUG = True
        run_rtk_sim(BEACON_SETS['6beacons'], W=5, stride=20, max_windows=3, dual=True)
    elif mode == 'quick':
        run_rtk_sim(BEACON_SETS['3beacons'], W=5, stride=20, max_windows=60)
    elif mode == 'dual_quick':
        for W in (1, 3, 5):
            run_rtk_sim(BEACON_SETS['3beacons'], W=W, stride=20, max_windows=30, dual=True)
        run_rtk_sim(BEACON_SETS['3beacons'], W=5, stride=20, max_windows=30, dual=False)
    elif mode == 'full':
        for key in ('3beacons', '6beacons'):
            for W in (1, 3, 5, 10, 20):
                run_rtk_sim(BEACON_SETS[key], W=W, stride=10)
    elif mode == 'full_dual':
        for W in (1, 3, 5, 10):
            run_rtk_sim(BEACON_SETS['3beacons'], W=W, stride=20, dual=True)
        for W in (1, 5):
            run_rtk_sim(BEACON_SETS['6beacons'], W=W, stride=20, dual=True)
        for W in (1, 5, 10):
            run_rtk_sim(BEACON_SETS['3beacons'], W=W, stride=20, dual=False)
